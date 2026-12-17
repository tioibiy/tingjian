"""Shared, source-faithful conditioning contract for training, UI and evaluation."""
from __future__ import annotations

import math

CAT_CONTEXTS = {
    "B": ("主人梳毛", "being brushed by its owner at home"),
    "F": ("等待食物", "waiting for food"),
    "I": ("陌生环境独处", "alone in an unfamiliar environment"),
}
AROUSAL = {"Low": "低唤醒", "Medium": "中唤醒", "High": "高唤醒"}
VALENCE = {"Negative": "负效价", "Neutral": "中性", "Positive": "正效价"}
BREEDS = {"husky": "哈士奇", "shiba": "柴犬"}
CAT_EMOTIONS = {
    "Angry": ("愤怒标签", "angry"), "Defense": ("防御标签", "defensive"),
    "Fighting": ("争斗标签", "fighting"), "Happy": ("愉快标签", "happy"),
    "HuntingMind": ("捕猎相关标签", "hunting-related"), "Mating": ("求偶标签", "mating-related"),
    "MotherCall": ("母猫呼唤标签", "mother calling"), "Paining": ("疼痛相关标签", "pain-related"),
    "Resting": ("休息标签", "resting"), "Warning": ("警告标签", "warning"),
}


def validate_condition(value):
    if not isinstance(value, dict):
        raise ValueError("条件必须是一个对象")
    animal = value.get("animal")
    allowed = ({"animal", "emotion"} if "emotion" in value else {"animal", "context"}) if animal == "cat" else {"animal", "breed", "arousal", "valence"}
    if set(value) != allowed:
        raise ValueError("生成条件字段不完整或包含未知字段")
    if animal == "cat":
        if "emotion" in value and value["emotion"] not in CAT_EMOTIONS:
            raise ValueError("请选择作者样例数据中的猫叫标签")
        if "context" in value and value["context"] not in CAT_CONTEXTS:
            raise ValueError("猫只支持三个已标注情境")
    elif animal == "dog":
        if value["breed"] not in BREEDS or value["arousal"] not in AROUSAL or value["valence"] not in VALENCE:
            raise ValueError("请选择支持的犬种、唤醒度与效价")
    else:
        raise ValueError("条件生成只支持猫和狗")
    return dict(value)


def condition_id(value):
    value = validate_condition(value)
    if value["animal"] == "cat":
        if "emotion" in value:
            return "cat_emotion_" + value["emotion"]
        return "cat_" + value["context"]
    return "_".join(("dog", value["breed"], value["arousal"], value["valence"]))


def caption(value):
    value = validate_condition(value)
    if value["animal"] == "cat":
        if "emotion" in value:
            return "A cat vocalization labelled " + CAT_EMOTIONS[value["emotion"]][1] + " in the source dataset."
        subject = "a cat meowing while " + CAT_CONTEXTS[value["context"]][1]
    else:
        subject = (f"a {value['breed']} dog vocalizing with {value['arousal'].lower()} arousal "
                   f"and {value['valence'].lower()} valence as perceived by human listeners")
    return "A close recording of " + subject + ". No speech or music."


def label(value):
    value = validate_condition(value)
    if value["animal"] == "cat":
        if "emotion" in value:
            return "猫 · " + CAT_EMOTIONS[value["emotion"]][0] + "（试验）"
        return "猫 · " + CAT_CONTEXTS[value["context"]][0]
    return " · ".join((BREEDS[value["breed"]], AROUSAL[value["arousal"]], VALENCE[value["valence"]]))


def make_job(condition, seed, duration=5):
    condition = validate_condition(condition)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("种子必须是 32 位非负整数")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or not 1 <= duration <= 5:
        raise ValueError("本次条件模型支持 1–5 秒")
    return {"benchmark_version": "animal-conditional-generation-v1",
            "job_id": f"{condition_id(condition)}-s{seed}", "label": condition["animal"],
            "animal_group": "mammal", "scenario": "conditioned", "condition": condition,
            "prompt": caption(condition), "duration_seconds": duration, "seed": seed}


def all_conditions():
    return ([{"animal": "cat", "context": context} for context in CAT_CONTEXTS] +
            [{"animal": "dog", "breed": breed, "arousal": arousal, "valence": valence}
             for breed in BREEDS for arousal in AROUSAL for valence in VALENCE])


def cat_emotion_conditions():
    return [{"animal": "cat", "emotion": name} for name in CAT_EMOTIONS]
