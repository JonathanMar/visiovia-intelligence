from typing import List
from shared.schemas.detection import Detection

NON_COMPLIANCE_LABEL = "no_helmet"
TARGET_CLASS_ID = 1
CONFIDENCE_THRESHOLD = 0.5


def detect_non_compliance(
    results,
    target_class: int = TARGET_CLASS_ID,
    threshold: float = CONFIDENCE_THRESHOLD
) -> List[Detection]:

    detections = []

    for result in results:
        if not result.boxes:
            continue

        for detection in result.boxes.data:
            *box, conf, cls = detection

            if int(cls) == target_class and float(conf) >= threshold:
                detections.append(
                    Detection(
                        label=NON_COMPLIANCE_LABEL,
                        confidence=float(conf),
                        bbox=[float(x) for x in box]
                    )
                )

    return detections