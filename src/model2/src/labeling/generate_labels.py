import numpy as np

def label_window(window_start, window_end, event_time, patient_end,
                 prediction_horizon_seconds, minimum_followup_seconds):
    """
    Returns 1 (event in horizon), 0 (known event-free through horizon), or None (exclude).
    Event time and all times must use the same elapsed-seconds origin.
    """
    if event_time is not None and np.isfinite(event_time):
        if event_time <= window_end:
            return None  # exclude windows at/after event
        if event_time <= window_end + prediction_horizon_seconds:
            return 1
        # A known later event still means event-free through the prediction horizon.
        return 0
    if patient_end >= window_end + minimum_followup_seconds:
        return 0
    return None  # insufficient follow-up / censored

def make_window_label(start, end, event_time, patient_end, cfg):
    return label_window(
        start, end, event_time, patient_end,
        cfg["prediction_horizon_seconds"],
        cfg["minimum_followup_after_window_seconds"]
    )
