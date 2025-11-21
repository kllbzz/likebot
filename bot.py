import os

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from telegram import Update, ReactionTypeEmoji
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

# =========================
# Config
# =========================

TOKEN = os.getenv("BOT_TOKEN")  # your bot token from BotFather
MODEL_NAME = "cointegrated/rubert-tiny-sentiment-balanced"
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.7"))  # 0..1


# =========================
# Load sentiment model once
# =========================

print("Loading sentiment model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

if torch.cuda.is_available():
    model.to("cuda")
    print("Model on CUDA")
else:
    print("Model on CPU")


def classify_sentiment(text: str) -> tuple[str, float]:
    """
    Return (label, confidence).
    label ∈ {"negative", "neutral", "positive"}
    confidence ∈ [0, 1] — probability of this label.
    """
    # Truncate very long messages just in case
    text = text[:1024]

    with torch.no_grad():
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
        ).to(model.device)

        logits = model(**inputs).logits
        # Convert logits to probabilities over 3 classes
        probs = torch.nn.functional.softmax(logits, dim=1)[0].cpu().numpy()

    label_id = int(probs.argmax())
    label = model.config.id2label[label_id].lower()  # "negative"/"neutral"/"positive"
    confidence = float(probs[label_id])
    return label, confidence


async def react_to_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    Main handler: decide whether to put 👍 / 👎 reaction to this message.
    """
    
    message = update.message
    if message is None:
        return

    if message.from_user and message.from_user.is_bot:
        return
    
    text = message.text or ""
    from_user = message.from_user
    user = (
        update.effective_user.username
        or (from_user.id if from_user is not None else "unknown")
    )


    # Log to console for debugging
    print(f"[MSG] {user}: {text}")

    # 1) Run sentiment classification
    label, confidence = classify_sentiment(text)
    print(f"[SENTIMENT] label={label}, confidence={confidence:.3f}")

    if confidence < CONFIDENCE_THRESHOLD:
        # Not sure -> do nothing
        print("[ACTION] confidence too low, no reaction")
        return

    # 2) Map sentiment to reaction emoji
    if label == "positive":
        emoji = "👍"
    elif label == "negative":
        emoji = "👎"
    else:
        # neutral -> no reaction
        print("[ACTION] neutral, no reaction")
        return

    # 3) Set reaction on the original message
    try:
        await update.effective_chat.set_message_reaction(
            message_id=message.message_id,
            reaction=[ReactionTypeEmoji(emoji)],
            is_big=False,
        )
        print(f"[ACTION] reacted with {emoji}")
    except Exception as e:
        print(f"[ERROR] failed to set reaction: {e}")


# =========================
# /start command
# =========================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Like-bot is running.\n"
        "I will react 👍 to positive messages and 👎 to negative ones.\n"
        "For neutral/uncertain messages I will stay silent."
    )


# =========================
# App bootstrap
# =========================

def main():
    if TOKEN is None:
        raise RuntimeError("BOT_TOKEN not found. Please set BOT_TOKEN env variable.")

    app = ApplicationBuilder().token(TOKEN).build()

    # /start command
    app.add_handler(CommandHandler("start", start))

    # Any text message except commands
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, react_to_message))

    print("Bot is running…")
    app.run_polling()


if __name__ == "__main__":
    main()
