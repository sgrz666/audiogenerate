def build(row, deviation=0):
    speed = row["relative_speed"]
    pace = "稍慢" if speed < 0.99 else "稍快" if speed > 1.01 else "适中"
    if deviation:
        pace = "比上次明显放慢" if deviation > 0 else "比上次明显加快"
    strength = (
        "轻微"
        if row["emotion_intensity"] < 0.4
        else "适度"
        if row["emotion_intensity"] < 0.7
        else "明显"
    )
    focus = "突出“" + "、".join(row["emphasis"]) + "”。" if row["emphasis"] else ""
    return f"{row['instruction']}用{strength}的{row['emotion']}语气，语速{pace}，吐字清楚。{focus}"
