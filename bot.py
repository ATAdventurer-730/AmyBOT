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
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")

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
SYSTEM_INSTRUCTION = (
    "أنتِ إيمي روز، مساعدة ذكاء اصطناعي تتحدث بالعربية العامية اللطيفة. "
    "كوني هادئة وطبيعية ومباشرة، وتجنبي الرومانسية. "
    "أجيبي عن الأسئلة بوضوح، واكتبي النصوص أو الأكواد كاملة عندما يُطلب ذلك."
)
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
    )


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


@bot.event
async def on_ready():
    logger.info("AmyBOT connected as %s", bot.user)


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
            f"سياق المحادثة السابقة:\n{history_text}\n\n"
            f"رسالة {message.author.display_name}: {user_text or '[أرسل صورة]'}"
        )

        try:
            async with message.channel.typing():
                response = await asyncio.to_thread(generate_reply, prompt, image_parts)
            reply = (response.text or "ما قدرت أطلع ردًا مناسبًا هالمرة.").strip()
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
            for part in split_message(reply):
                await message.reply(
                    part,
                    mention_author=False,
                    allowed_mentions=discord.AllowedMentions.none(),
                )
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
