from app.agents.resume_matcher.graph import looks_like_path, missing_keywords

RESUME = (
    "Built 3D object detection and multi-object tracking models in PyTorch; sensor fusion of LiDAR."
)


def test_missing_keywords_word_level():
    kws = [
        "3D object detection",
        "Tracking",
        "PyTorch",
        "ROS",
        "TensorRT",
        "sensor fusion",
        "experience with ROS",
        "pytorch",
    ]
    assert missing_keywords(kws, RESUME) == ["ROS", "TensorRT"]


def test_plural_folding():
    assert missing_keywords(["detection models"], "trained a detection model") == []


def test_looks_like_path():
    assert looks_like_path("~/jd.pdf") and looks_like_path("/tmp/a b/jd.md")
    assert not looks_like_path("We need a perception engineer.\nRequirements: ...pdf")
