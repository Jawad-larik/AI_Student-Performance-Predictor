import math


def grade(math_score, reading_score, writing_score):
    scores = [math_score, reading_score, writing_score]
    if not all(math.isfinite(s) and 0 <= s <= 100 for s in scores):
        raise ValueError("Scores must be finite values in [0, 100]")
    average = sum(scores) / 3
    return average, "Low" if average < 60 else "Medium" if average <= 80 else "High"
