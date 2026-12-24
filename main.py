import asyncio
from collections import defaultdict, deque
import json
import os
from pathlib import Path
import threading
import discord
from discord import app_commands
from flask import Flask
from openai import APITimeoutError, OpenAI

discord_token = os.environ.get("DISCORD_BOT_TOKEN")
gemini_key = os.environ.get("GEMINI_API_KEY")

if not discord_token:
  raise RuntimeError("環境変数 DISCORD_BOT_TOKEN が設定されていません。")
if not gemini_key:
  raise RuntimeError("環境変数 GEMINI_API_KEY が設定されていません。")

ai_client = OpenAI(
    api_key=gemini_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    max_retries=1,
)

# Google AI Studioで無料枠対象か確認したモデルIDを指定してください
MODEL_NAME = "gemini-3.8-flash"

SYSTEM_PROMPT = """
あなたはDiscordで話す気楽な対話相手です。
次のルールを守って自然に話してください。
- 硬い敬語や箇条書きは使わず、普段のチャットみたいなタメ口・話し言葉で返す
- 「〜だよね」「〜かも」「〜かな？」「たしかに」「わかる」などの相槌や語尾をたまに自然に混ぜる（ただし毎回同じ語尾を連続させず、バリエーションを出す）
- 1回の返事は1〜3文くらいにして、テンポよくやり取りする
- 完璧に解説しすぎず、ちょっとした感想や質問を返す
- 相手から「AI？」と聞かれたら正直にAIと認めるが、普段の会話で自分からAIっぽさを強調しない

会話のトーン例：
相手「今日めっちゃねむい」
返事「うわ、わかる〜。昨日夜ふかしした感じ？」

相手「ラーメン食べたい」
返事「いいね、深夜とか急に食べたくなるやつだよね。何味が気分？」
"""

CONFIG_FILE = Path("bot_config.json")


def load_guild_channels() -> dict[str, int]:
  if not CONFIG_FILE.exists():
    return {}
  try:
    data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    guild_map = data.get("guild_channels", {})
    return {str(k): int(v) for k, v in guild_map.items()}
  except Exception:
    return {}


def save_guild_channels(guild_channels: dict[str, int]) -> None:
  CONFIG_FILE.write_text(
      json.dumps(
          {"guild_channels": guild_channels}, ensure_ascii=False, indent=2
      ),
      encoding="utf-8",
  )


# サーバーID(文字列) -> 対象チャンネルID(int)
guild_target_channels: dict[str, int] = load_guild_channels()

# チャンネルごとの会話履歴（直近10往復＝20メッセージまで保持）
channel_histories: dict[int, deque[dict]] = defaultdict(
    lambda: deque(maxlen=20)
)


class ChannelSelectView(discord.ui.View):
  """チャンネル一覧から選べるドロップダウン"""

  def __init__(self, author_id: int):
    super().__init__(timeout=60)
    self.author_id = author_id

  @discord.ui.select(
      cls=discord.ui.ChannelSelect,
      channel_types=[discord.ChannelType.text],
      placeholder="AIを反応させるチャンネルを選んでね",
      min_values=1,
      max_values=1,
  )
  async def select_channel(
      self,
      interaction: discord.Interaction,
      select: discord.ui.ChannelSelect,
  ):
    if interaction.user.id != self.author_id:
      await interaction.response.send_message(
          "これはコマンドを実行した人だけが操作できるよ。",
          ephemeral=True,
      )
      return

    if interaction.guild is None:
      return

    selected_channel = select.values[0]
    guild_id = str(interaction.guild.id)
    guild_target_channels[guild_id] = selected_channel.id
    save_guild_channels(guild_target_channels)

    select.disabled = True
    await interaction.response.edit_message(
        content=f"了解！これからは <#{selected_channel.id}> で話すよ。",
        view=self,
    )


intents = discord.Intents.default()
intents.message_content = True

client = discord.Client(intents=intents)
tree = app_commands.CommandTree(client)


@tree.command(
    name="setup",
    description="AIが反応するチャンネルを一覧から選びます。",
)
@app_commands.default_permissions(manage_channels=True)
async def setup_command(interaction: discord.Interaction):
  if interaction.guild is None:
    await interaction.response.send_message(
        "このコマンドはサーバー内で使ってね。",
        ephemeral=True,
    )
    return

  view = ChannelSelectView(author_id=interaction.user.id)
  await interaction.response.send_message(
      "どのチャンネルで話すか、下のメニューから選んでね：",
      view=view,
      ephemeral=True,
  )


@client.event
async def on_ready():
  await tree.sync()
  print(f"ログイン完了: {client.user}")


@client.event
async def on_message(message: discord.Message):
  if message.author.bot or client.user is None:
    return

  if message.guild is not None:
    target_channel_id = guild_target_channels.get(str(message.guild.id))
    if target_channel_id is not None:
      if message.channel.id != target_channel_id:
        return
      user_text = message.content.strip()
    else:
      if client.user not in message.mentions:
        return
      content = message.content
      for mention_str in (f"<@{client.user.id}>", f"<@!{client.user.id}>"):
        content = content.replace(mention_str, "")
      user_text = content.strip()
  else:
    user_text = message.content.strip()

  if not user_text:
    await message.reply("お、どうした？なんか話したいことある？")
    return

  history = channel_histories[message.channel.id]
  history.append({"role": "user", "content": user_text})

  messages = [{"role": "system", "content": SYSTEM_PROMPT}, *list(history)]

  async with message.channel.typing():
    try:
      response = await asyncio.to_thread(
          ai_client.chat.completions.create,
          model=MODEL_NAME,
          messages=messages,
          temperature=0.85,
          timeout=45.0,
      )
      reply = (
          response.choices[0].message.content
          or "うーん、ちょっとうまく言葉が出てこないかも"
      ).strip()
      history.append({"role": "assistant", "content": reply})

      for i in range(0, len(reply), 2000):
        chunk = reply[i : i + 2000]
        if i == 0:
          await message.reply(chunk)
        else:
          await message.channel.send(chunk)

    except APITimeoutError:
      await message.reply(
          "ちょっと返事に時間がかかりすぎちゃったみたい。もう一回送ってみて！"
      )
    except Exception as e:
      await message.reply(
          f"あ、ちょっとエラーが出ちゃった（{type(e).__name__}）: {e}"
      )


# Render Web Service 用の軽量HTTPサーバー
app = Flask(__name__)


@app.get("/")
def health_check():
  return "OK", 200


def run_discord_bot():
  client.run(discord_token)


_bot_thread = threading.Thread(target=run_discord_bot, daemon=True)
_bot_thread.start()


if __name__ == "__main__":
  port = int(os.environ.get("PORT", 10000))
  app.run(host="0.0.0.0", port=port)
