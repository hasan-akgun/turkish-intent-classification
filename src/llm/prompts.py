"""Versioned prompts for LLM intent classification (MASSIVE tr-TR, 60 intents).

Prompt text is English; the utterances stay Turkish. Few-shot examples are drawn
from the train split only, with a fixed seed. Bump PROMPT_VERSION on any change.
"""
import json
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROMPT_VERSION = "v1"
UNKNOWN_LABEL = "UNKNOWN"

with open(ROOT / "configs" / "label_to_id.json", encoding="utf-8") as file:
    ALL_LABELS = list(json.load(file).keys())

# Short descriptions written from the MASSIVE intent names. Review with Member 3 before freezing.
LABEL_DESCRIPTIONS = {
    "alarm_query": "asking which alarms are set",
    "alarm_remove": "deleting or cancelling an alarm",
    "alarm_set": "setting or creating an alarm",
    "audio_volume_down": "lowering the volume",
    "audio_volume_mute": "muting the sound or stopping the assistant from speaking",
    "audio_volume_other": "other volume requests (e.g. set to a specific level)",
    "audio_volume_up": "raising the volume",
    "calendar_query": "asking about calendar events",
    "calendar_remove": "deleting a calendar event",
    "calendar_set": "creating a calendar event or reminder",
    "cooking_query": "questions about cooking (times, techniques, ingredients)",
    "cooking_recipe": "asking for a recipe",
    "datetime_convert": "converting time between time zones or formats",
    "datetime_query": "asking the current date, time or day",
    "email_addcontact": "adding an email contact",
    "email_query": "checking or reading emails",
    "email_querycontact": "looking up a contact's email information",
    "email_sendemail": "writing or sending an email",
    "general_greet": "greetings and small social phrases",
    "general_joke": "asking for a joke",
    "general_quirky": "chit-chat and other general requests that fit no other intent",
    "iot_cleaning": "controlling a cleaning robot or cleaning device",
    "iot_coffee": "controlling a coffee machine",
    "iot_hue_lightchange": "changing the colour of smart lights",
    "iot_hue_lightdim": "dimming smart lights",
    "iot_hue_lightoff": "turning smart lights off",
    "iot_hue_lighton": "turning smart lights on",
    "iot_hue_lightup": "brightening smart lights",
    "iot_wemo_off": "turning a smart plug or device off",
    "iot_wemo_on": "turning a smart plug or device on",
    "lists_createoradd": "creating a list or adding an item to a list",
    "lists_query": "reading or asking about a list",
    "lists_remove": "removing an item or a whole list",
    "music_dislikeness": "saying one dislikes a song or artist",
    "music_likeness": "saying one likes a song or artist",
    "music_query": "asking what music or song is playing",
    "music_settings": "music playback settings (repeat, shuffle, skip, etc.)",
    "news_query": "asking for news",
    "play_audiobook": "playing an audiobook",
    "play_game": "playing a game",
    "play_music": "playing a song, artist or playlist",
    "play_podcasts": "playing a podcast",
    "play_radio": "playing a radio station",
    "qa_currency": "currency exchange rates and conversion",
    "qa_definition": "asking for the definition or meaning of a word or thing",
    "qa_factoid": "general factual questions",
    "qa_maths": "maths calculations",
    "qa_stock": "stock prices and market information",
    "recommendation_events": "recommendations for events",
    "recommendation_locations": "recommendations for places or restaurants",
    "recommendation_movies": "recommendations for movies",
    "social_post": "posting on social media",
    "social_query": "checking social media content",
    "takeaway_order": "ordering takeaway food",
    "takeaway_query": "asking about a takeaway order or restaurant availability",
    "transport_query": "public transport and route information",
    "transport_taxi": "booking or calling a taxi",
    "transport_ticket": "buying or asking about transport tickets",
    "transport_traffic": "asking about traffic conditions",
    "weather_query": "asking about the weather",
}
assert set(LABEL_DESCRIPTIONS) == set(ALL_LABELS), "descriptions must cover exactly the 60 labels"


def select_few_shot(per_label=1, seed=42):
    """Fixed few-shot set from the TRAIN split only: per_label examples per intent."""
    train = pd.read_csv(ROOT / "data" / "processed" / "train.csv", dtype=str, keep_default_na=False)
    rng = random.Random(seed)
    chosen = []
    for label in ALL_LABELS:
        rows = train[train["label"] == label].sort_values("sample_id")
        indices = rng.sample(range(len(rows)), min(per_label, len(rows)))
        chosen.extend(rows.iloc[i] for i in sorted(indices))
    rng.shuffle(chosen)
    return [{"sample_id": row["sample_id"], "text": row["text"], "label": row["label"]} for row in chosen]


def build_system_prompt(allow_unknown=False, few_shot=None):
    label_lines = "\n".join(f"- {label}: {LABEL_DESCRIPTIONS[label]}" for label in ALL_LABELS)
    parts = [
        "You are an intent classifier for a Turkish voice assistant. "
        "Classify the Turkish user utterance into exactly one of the following 60 intents.",
        "Intents:\n" + label_lines,
    ]
    if allow_unknown:
        parts.append(
            f"If the utterance does not fit any listed intent (the assistant does not support the request), "
            f'answer "{UNKNOWN_LABEL}". Do not guess when no intent applies.'
        )
    else:
        parts.append("Every utterance belongs to one of the intents above; always choose the closest one.")
    parts.append('Respond with only a JSON object on one line: {"intent": "<intent name>"}. No other text.')
    if few_shot:
        examples = "\n".join(
            f'Utterance: {item["text"]}\n{json.dumps({"intent": item["label"]}, ensure_ascii=False)}' for item in few_shot
        )
        parts.append("Examples:\n" + examples)
    return "\n\n".join(parts)


def build_user_message(text):
    return f"Utterance: {text}"


def prompt_manifest(allow_unknown, few_shot):
    return {
        "prompt_version": PROMPT_VERSION,
        "allow_unknown": allow_unknown,
        "few_shot_sample_ids": [item["sample_id"] for item in few_shot] if few_shot else [],
        "system_prompt": build_system_prompt(allow_unknown, few_shot),
    }
