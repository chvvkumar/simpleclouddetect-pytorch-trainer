from cloudtrainer.schemas import JobRequest, ScanRequest, PredictUrlRequest


def test_job_request_defaults():
    r = JobRequest(data_dir="/data")
    assert r.preset == "balanced"
    assert r.overrides == {}


def test_scan_request():
    assert ScanRequest(data_dir="/data").data_dir == "/data"


def test_predict_url_request():
    assert PredictUrlRequest(image_url="http://x/y.jpg").image_url.endswith("y.jpg")
