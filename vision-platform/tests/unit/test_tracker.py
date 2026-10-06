import pytest
from api.live import CentroidTracker

def test_centroid_tracker_empty_input_with_tracked_objects():
    """Garante que o tracker não trava com ValueError quando detecções caem para zero."""
    tracker = CentroidTracker(max_disappeared=5)
    line = [0.0, 0.5, 1.0, 0.5]
    
    # 1. Simula frame com 1 veículo
    dets1 = [{"label": "car", "category": "vehicle", "confidence": 0.9, "bbox": [0.1, 0.1, 0.3, 0.3]}]
    res1 = tracker.update(dets1, 640, 480, line)
    assert len(res1) == 1
    assert "track_id" in res1[0]
    
    # 2. Próximo frame não tem detecção (0 objetos)
    # Antes do fix, isto causava: ValueError: zero-size array to reduction operation minimum
    dets2 = []
    res2 = tracker.update(dets2, 640, 480, line)
    assert res2 == []
