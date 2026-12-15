from inspire_teleop import paths


def test_new_paths_when_nothing_on_disk(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    assert paths.share_app_dir() == tmp_path / "share" / paths.APP_SLUG
    assert paths.config_app_dir() == tmp_path / "config" / paths.APP_SLUG


def test_legacy_data_dir_still_used(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    (tmp_path / "inspire-hand-teleop" / "demos").mkdir(parents=True)
    assert paths.share_app_dir() == tmp_path / "inspire-hand-teleop"
    assert paths.default_demo_dir() == tmp_path / "inspire-hand-teleop" / "demos"


def test_airux_inspire_hand_legacy_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    (tmp_path / "airux-inspire-hand" / "demos").mkdir(parents=True)
    assert paths.share_app_dir() == tmp_path / "airux-inspire-hand"
