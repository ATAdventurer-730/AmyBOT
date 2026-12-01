import asyncio
import json
import logging
import os
import tempfile
from pathlib import Path

import discord
from google import genai
from google.genai import types

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("amybot")

ENV_FILE = Path(__file__).resolve().with_name(".env")


def load_env_file(path: Path) -> None:
    """Load simple KEY=VALUE entries into the process environment."""
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            key, separator, value = line.partition("=")
            if not separator:
                continue
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, value)
    except FileNotFoundError:
        logger.warning(".env file not found; using hosting environment variables.")
    except OSError:
        logger.exception("Could not read .env file")


load_env_file(ENV_FILE)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
DISCORD_BOT_TOKEN = os.getenv("DISCORD_BOT_TOKEN")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
CREATOR_ID = 1433490348406997145
CREATOR_MENTION = f"<@{CREATOR_ID}>"
creator_profile_context = f"مُطوّرتك هو {CREATOR_MENTION} (معرّف Discord: {CREATOR_ID})."

if not GEMINI_API_KEY:
    raise RuntimeError("متغير البيئة GEMINI_API_KEY غير موجود.")
if not DISCORD_BOT_TOKEN:
    raise RuntimeError("متغير البيئة DISCORD_BOT_TOKEN غير موجود.")

ai = genai.Client(api_key=GEMINI_API_KEY)
intents = discord.Intents.default()
intents.message_content = True
bot = discord.Client(intents=intents)

MEMORY_FILE = Path(__file__).resolve().with_name("memory.json")
MAX_HISTORY_PER_USER = 20
MAX_STORED_USERS = 500
MAX_IMAGE_BYTES = 8 * 1024 * 1024
REACTION_EMOJIS = ["👍", "🙂", "😂", "😮", "😢", "🎉", "👀", "🤔", "🙏", "🔥"]
SYSTEM_INSTRUCTION = (
    "أنتِ إيمي روز، مساعدة ذكاء اصطناعي تتحدث بالعربية العامية اللطيفة. "
    "كوني هادئة وطبيعية ومباشرة، وتجنبي الرومانسية. "
    "أجيبي عن الأسئلة بوضوح، واكتبي النصوص أو الأكواد كاملة عندما يُطلب ذلك."
)
RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "reply": {"type": "STRING"},
        "reaction_target": {
            "type": "STRING",
            "enum": ["user_message", "bot_reply", "none"],
        },
        "reaction_emoji": {
            "type": "STRING",
            "enum": REACTION_EMOJIS,
        },
    },
    "required": ["reply", "reaction_target", "reaction_emoji"],
}
user_histories: dict[str, list[dict[str, str]]] = {}
user_locks: dict[str, asyncio.Lock] = {}
memory_lock = asyncio.Lock()


def load_memory() -> dict[str, list[dict[str, str]]]:
    try:
        data = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        return {
            str(user_id): [
                item for item in history[-MAX_HISTORY_PER_USER:]
                if isinstance(item, dict)
                and isinstance(item.get("role"), str)
                and isinstance(item.get("text"), str)
            ]
            for user_id, history in list(data.items())[-MAX_STORED_USERS:]
            if isinstance(history, list)
        }
    except (OSError, json.JSONDecodeError):
        logger.warning("Memory file could not be read; starting with empty memory.")
        return {}


async def save_memory() -> None:
    async with memory_lock:
        temporary_path = None
        try:
            MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=MEMORY_FILE.parent, delete=False
            ) as temporary:
                json.dump(user_histories, temporary, ensure_ascii=False, separators=(",", ":"))
                temporary_path = Path(temporary.name)
            temporary_path.replace(MEMORY_FILE)
        except OSError:
            logger.exception("Could not save conversation memory")
            if temporary_path:
                temporary_path.unlink(missing_ok=True)


def is_quota_error(error: Exception) -> bool:
    text = str(error).lower()
    return "429" in text or "quota" in text or "resourceexhausted" in text


def generate_reply(prompt: str, image_parts: list[types.Part]):
    return ai.models.generate_content(
        model=GEMINI_MODEL,
        contents=[prompt, *image_parts],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=RESPONSE_SCHEMA,
        ),
    )


def parse_ai_result(response_text: str | None) -> dict[str, str]:
    """Parse and validate structured output; never execute model-provided text."""
    try:
        result = json.loads(response_text or "")
    except (json.JSONDecodeError, TypeError):
        logger.warning("Gemini returned invalid structured output; suppressing reaction.")
        return {"reply": (response_text or "").strip(), "reaction_target": "none", "reaction_emoji": ""}

    if not isinstance(result, dict):
        return {"reply": "", "reaction_target": "none", "reaction_emoji": ""}
    reply = result.get("reply")
    target = result.get("reaction_target")
    emoji = result.get("reaction_emoji")
    return {
        "reply": reply.strip() if isinstance(reply, str) else "",
        "reaction_target": target if target in {"user_message", "bot_reply", "none"} else "none",
        "reaction_emoji": emoji if isinstance(emoji, str) and emoji in REACTION_EMOJIS else "",
    }


def split_message(text: str, limit: int = 1900) -> list[str]:
    chunks = []
    while len(text) > limit:
        boundary = text.rfind("\n", 0, limit)
        if boundary < limit // 2:
            boundary = limit
        chunks.append(text[:boundary])
        text = text[boundary:].lstrip()
    if text:
        chunks.append(text)
    return chunks


async def apply_reaction(
    incoming_message: discord.Message,
    sent_messages: list[discord.Message],
    action: dict[str, str],
) -> None:
    """Add a standard Unicode reaction in DMs or guild channels, if selected."""
    target = action["reaction_target"]
    emoji = action["reaction_emoji"]
    logger.info("Reaction decision: context=%s target=%s emoji=%s", "DM" if incoming_message.guild is None else "guild", target, emoji or "(none)")
    if target == "none" or not emoji:
        logger.info("No reaction selected by AI.")
        return

    if incoming_message.guild is not None:
        bot_member = incoming_message.guild.me
        if bot_member is None:
            logger.warning("Skipping reaction: bot member is not cached in guild.")
            return
        permissions = incoming_message.channel.permissions_for(bot_member)
        missing = [
            name for name, allowed in (
                ("Add Reactions", permissions.add_reactions),
                ("Read Message History", permissions.read_message_history),
            ) if not allowed
        ]
        if missing:
            logger.warning("Skipping reaction: missing permission(s): %s", ", ".join(missing))
            return

    if target == "user_message":
        target_message = incoming_message
    elif target == "bot_reply" and sent_messages:
        target_message = sent_messages[0]
    else:
        logger.warning("Skipping reaction: invalid target=%s or no bot reply", target)
        return

    try:
        await target_message.add_reaction(emoji)
        logger.info("Added Unicode reaction %s to message %s", emoji, target_message.id)
    except discord.Forbidden:
        logger.exception("Discord denied adding reaction; check channel permissions")
    except discord.HTTPException:
        logger.exception("Discord API failed while adding reaction")


@bot.event
async def on_ready():
    global creator_profile_context
    logger.info("AmyBOT connected as %s", bot.user)
    try:
        creator = await bot.fetch_user(CREATOR_ID)
        display_name = creator.global_name or creator.name
        creator_profile_context = (
            f"مُطوّرتك هو {CREATOR_MENTION}، واسمه الظاهر في Discord هو {display_name} "
            f"(اسم المستخدم: {creator.name}، معرّف الحساب: {CREATOR_ID}). "
            "تذكّري أن GitHub Copilot ساعدك أنت ومطورك في صياغة وتطوير كودك. "
            "لا تدّعي معرفة معلومات شخصية أخرى عنه؛ لا تعرفين إلا بيانات Discord المتاحة هنا "
            "وما يشاركك به بنفسه في المحادثة."
        )
        logger.info("Loaded creator public profile: %s (%s)", display_name, CREATOR_ID)
    except discord.HTTPException:
        logger.exception("Could not fetch creator Discord profile; using configured account ID.")


@bot.event
async def on_message(message: discord.Message):
    if message.author.bot or bot.user is None:
        return

    is_dm = isinstance(message.channel, discord.DMChannel)
    is_mentioned = bot.user in message.mentions
    is_reply_to_bot = (
        message.reference is not None
        and getattr(message.reference.resolved, "author", None) == bot.user
    )
    has_name_trigger = any(name in message.content for name in ("إيمي", "ايمي"))
    if not is_dm and not (is_mentioned or is_reply_to_bot or has_name_trigger):
        return

    user_id = str(message.author.id)
    lock = user_locks.setdefault(user_id, asyncio.Lock())
    async with lock:
        history = user_histories.setdefault(user_id, [])
        user_text = message.content.strip()
        image_parts: list[types.Part] = []

        for attachment in message.attachments:
            content_type = attachment.content_type or ""
            if not content_type.startswith("image/"):
                continue
            if attachment.size > MAX_IMAGE_BYTES:
                await message.reply("حجم الصورة كبير؛ الحد 8 ميغابايت.", mention_author=False)
                continue
            try:
                image_data = await attachment.read()
                image_parts.append(types.Part.from_bytes(data=image_data, mime_type=content_type))
            except (discord.HTTPException, ValueError):
                logger.exception("Could not read image attachment")

        if not user_text and not image_parts:
            return

        history_text = "\n".join(
            f"{item['role']}: {item['text']}" for item in history[-10:]
        ) or "لا يوجد سياق سابق."
        prompt = (
            f"{SYSTEM_INSTRUCTION}\n\n"
            f"معلومات ثابتة عنك وعن مطوّرك: {creator_profile_context}\n\n"
            f"سياق المحادثة السابقة:\n{history_text}\n\n"
            f"رسالة {message.author.display_name}: {user_text or '[أرسل صورة]'}\n\n"
            "أعد كائن JSON بالحقول المحددة فقط: reply هو الرد الظاهر للمستخدم، "
            "reaction_target أحد user_message أو bot_reply أو none، وreaction_emoji إيموجي Unicode "
            "من الخيارات. قرري التفاعل فقط إذا كانت الرسالة تستحقه أو طلب المستخدم ذلك صراحةً؛ "
            "وإلا اختاري none. الخيارات المسموحة: " + ", ".join(REACTION_EMOJIS) + ". "
            "يجب أن يكون reaction_emoji واحدًا من الخيارات حتى عندما يكون reaction_target=none؛ "
            "وسيتجاهل السكربت الإيموجي عند اختيار none. لا تذكري حقول التحكم أو قرار التفاعل داخل الرد الظاهر."
        )

        try:
            async with message.channel.typing():
                response = await asyncio.to_thread(generate_reply, prompt, image_parts)
            result = parse_ai_result(response.text)
            reply = result["reply"] or "ما قدرت أطلع ردًا مناسبًا هالمرة."
            history.extend([
                {"role": "المستخدم", "text": user_text or "[أرسل صورة]"},
                {"role": "إيمي", "text": reply},
            ])
            history[:] = history[-MAX_HISTORY_PER_USER:]
            if len(user_histories) > MAX_STORED_USERS:
                oldest_user = next(iter(user_histories))
                if oldest_user != user_id:
                    user_histories.pop(oldest_user, None)
            await save_memory()

            sent_messages = []
            for part in split_message(reply):
                sent_messages.append(await message.reply(
                    part,
                    mention_author=False,
                    allowed_mentions=discord.AllowedMentions.none(),
                ))
            await apply_reaction(message, sent_messages, result)
        except Exception as error:
            logger.exception("AI response failed")
            if is_quota_error(error):
                response_text = "وصل البوت مؤقتًا إلى حد استخدام الذكاء الاصطناعي. جرّب لاحقًا."
            else:
                response_text = "واجهت مشكلة أثناء إنشاء الرد. حاول مرة أخرى لاحقًا."
            await message.reply(response_text, mention_author=False)


if __name__ == "__main__":
    user_histories = load_memory()
    bot.run(DISCORD_BOT_TOKEN)
