"""Tests du kit de fine-tuning : correspondance des classes, convertisseurs, absence de fuite train/val/test."""
import json
import warnings
import zipfile

import cv2
import numpy as np
import pytest
import yaml

from vehicle_counter.detector import resolve_classes
from vehicle_counter.finetune import (ClassMapper, Sample, build_dataset, export_cvat_yolo_zip, extract_frames,
                                      group_from_stem, load_finetune_config, norm_name, read_manifest_test_groups,
                                      read_mio_tcd, read_ua_detrac, read_yolo_dir, slug, split_groups)

CLASSES = ["voiture", "moto", "bus", "camion", "triporteur"]


@pytest.fixture
def mapper():
    return ClassMapper(CLASSES, load_finetune_config()["mapping"])


def _img(path, w=200, h=100, value=200):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((h, w, 3), value, np.uint8))
    return path


# --------------------------------------------------------------------------- noms et classes


def test_norm_and_slug():
    assert norm_name("Three wheelers (CNG)") == "three_wheelers_(cng)"
    assert slug("Road traffic video (online-video-cutter.com).mp4") == "road_traffic_video_online_video_cutter_com"
    assert group_from_stem("casa_01__f000123") == "casa_01"
    assert group_from_stem("MVI_20011_img00031_jpg.rf.8a3b") == group_from_stem("MVI_20011_img00077_jpg.rf.ffee")


def test_mapper_public_dataset_names(mapper):
    assert CLASSES[mapper("car")] == "voiture"
    assert CLASSES[mapper("Truck")] == "camion"
    assert CLASSES[mapper("three wheelers (CNG)")] == "triporteur"
    assert CLASSES[mapper("articulated_truck")] == "camion"
    assert CLASSES[mapper("motorbike")] == "moto"
    assert CLASSES[mapper("triporteur")] == "triporteur"      # nom déjà dans les classes du projet
    assert mapper("person") is None and mapper.dropped["person"] == 1
    assert mapper("soucoupe volante") is None and mapper.unknown["soucoupe_volante"] == 1


def test_mapper_rejects_target_outside_classes():
    with pytest.raises(ValueError):
        ClassMapper(["voiture"], {"bus": "autobus"})("bus")


def test_resolve_classes_for_finetuned_models():
    coco = {i: f"c{i}" for i in range(80)}
    cfg = {2: "voiture", 3: "moto", 5: "bus", 7: "camion"}
    assert resolve_classes(coco, cfg) == cfg
    ft = {0: "voiture", 1: "moto", 2: "bus", 3: "camion", 4: "triporteur"}
    assert resolve_classes(ft, "auto") == ft
    assert resolve_classes(ft, {0: "voiture", 3: "camion"}) == {0: "voiture", 3: "camion"}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert resolve_classes(ft, cfg) == ft  # ids COCO avec un modèle fine-tuné : on prend ceux du modèle
        assert w


# --------------------------------------------------------------------------- lecteurs


def test_read_roboflow_yolo_export(tmp_path, mapper):
    root = tmp_path / "dhaka"
    root.mkdir()
    (root / "data.yaml").write_text(yaml.safe_dump({"names": ["car", "rickshaw", "person"]}))
    for split in ("train", "valid"):
        _img(root / split / "images" / f"{split}_a.jpg")
        (root / split / "labels").mkdir(parents=True)
        (root / split / "labels" / f"{split}_a.txt").write_text("0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n2 0.1 0.1 0.1 0.1\n")
    samples = read_yolo_dir(root, mapper)
    assert len(samples) == 2
    assert sorted(c for c, *_ in samples[0].boxes) == [0, 4]  # car -> voiture, rickshaw -> triporteur ; person ignorée


def test_read_cvat_yolo11_export(tmp_path, mapper):
    root = tmp_path / "cvat"
    (root / "obj_train_data").mkdir(parents=True)
    (root / "obj.names").write_text("\n".join(CLASSES))
    _img(root / "obj_train_data" / "casa_01__f000025.jpg")
    (root / "obj_train_data" / "casa_01__f000025.txt").write_text("4 0.5 0.5 0.3 0.3\n")
    (s,) = read_yolo_dir(root, mapper)
    assert s.group == "casa_01" and s.boxes[0][0] == 4


def test_read_ua_detrac(tmp_path, mapper):
    xml = tmp_path / "xml" / "MVI_20011.xml"
    xml.parent.mkdir()
    xml.write_text("""<sequence name="MVI_20011">
      <ignored_region><box left="0" top="0" width="50" height="20"/></ignored_region>
      <frame num="1"><target_list>
        <target id="1"><box left="100" top="40" width="40" height="20"/><attribute vehicle_type="car"/></target>
        <target id="2"><box left="10" top="50" width="60" height="40"/><attribute vehicle_type="van"/></target>
      </target_list></frame>
      <frame num="2"><target_list/></frame>
      <frame num="11"><target_list>
        <target id="1"><box left="120" top="40" width="40" height="20"/><attribute vehicle_type="bus"/></target>
      </target_list></frame>
    </sequence>""")
    for n in (1, 2, 11):
        _img(tmp_path / "img" / "MVI_20011" / f"img{n:05d}.jpg")
    samples = read_ua_detrac(xml.parent, tmp_path / "img", mapper, stride=10)
    assert [s.image.name for s in samples] == ["img00001.jpg", "img00011.jpg"]
    s = samples[0]
    assert s.group == "mvi_20011" and s.ignore_regions == [(0.0, 0.0, 50.0, 20.0)]
    assert s.boxes[0] == pytest.approx((0, 0.6, 0.5, 0.2, 0.2))
    assert samples[1].boxes[0][0] == 2  # bus


def test_read_mio_tcd(tmp_path, mapper):
    _img(tmp_path / "train" / "00000001.jpg", 100, 50)
    (tmp_path / "gt.csv").write_text("00000001,articulated_truck,10,10,30,30\n00000001,pedestrian,0,0,5,5\n")
    (s,) = read_mio_tcd(tmp_path / "gt.csv", tmp_path / "train", mapper)
    assert len(s.boxes) == 1 and s.boxes[0][0] == 3
    assert mapper.dropped["pedestrian"] == 1


# --------------------------------------------------------------------------- vidéos et manifeste


def test_extract_frames_and_manifest(tmp_path):
    video = tmp_path / "Ma vidéo test.mp4"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(35):
        vw.write(np.full((48, 64, 3), i * 5, np.uint8))
    vw.release()
    imgs = extract_frames(video, tmp_path / "frames", every_s=1.0)
    assert [p.name for p in imgs] == ["ma_vid_o_test__f000000.jpg", "ma_vid_o_test__f000010.jpg",
                                      "ma_vid_o_test__f000020.jpg", "ma_vid_o_test__f000030.jpg"]
    man = tmp_path / "manifest.csv"
    man.write_text("video,condition,split\ncarrefour_A,jour,test\nroute_B,nuit,reglage\n")
    assert read_manifest_test_groups(man) == {"carrefour_a"}


# --------------------------------------------------------------------------- construction du jeu


def _samples(tmp_path, groups, per_group=5):
    out = []
    for g in groups:
        for i in range(per_group):
            p = _img(tmp_path / "src" / f"{g}__f{i:06d}.jpg")
            out.append(Sample(p, [(0, 0.5, 0.5, 0.2, 0.2), (4, 0.99, 0.5, 0.1, 0.1)], g, "local"))
    return out


def test_split_groups_is_deterministic_and_never_empty():
    g = [f"v{i}" for i in range(10)]
    assert split_groups(g, 0.2, 42) == split_groups(list(reversed(g)), 0.2, 42)
    assert len(split_groups(g, 0.2, 42)) == 2
    assert len(split_groups(["a", "b"], 0.2, 0)) == 1 and split_groups(["a"], 0.2, 0) == set()


def test_build_dataset_no_leakage(tmp_path):
    samples = _samples(tmp_path, ["v1", "v2", "v3", "v4", "test_cam"])
    stats = build_dataset(samples, tmp_path / "ds", CLASSES, val_ratio=0.25, seed=1, test_groups={"test_cam"})
    tr = {p.stem.split("__")[1] for p in (tmp_path / "ds" / "images" / "train").iterdir()}
    va = {p.stem.split("__")[1] for p in (tmp_path / "ds" / "images" / "val").iterdir()}
    assert tr and va and not (tr & va)                      # aucune vidéo des deux côtés
    assert "test_cam" not in tr | va and stats["excluded_test_images"] == 5
    assert stats["images"]["train"] + stats["images"]["val"] == 20
    data = yaml.safe_load((tmp_path / "ds" / "data.yaml").read_text())
    assert data["names"] == dict(enumerate(CLASSES)) and data["train"] == "images/train"
    assert "path" not in data  # jeu portable : Ultralytics prend le dossier du data.yaml
    lab = next((tmp_path / "ds" / "labels" / "train").iterdir()).read_text().splitlines()
    c, xc, yc, w, h = lab[1].split()
    assert c == "4" and float(xc) + float(w) / 2 <= 1.0 + 1e-6  # boîte qui dépasse : recadrée
    assert json.loads((tmp_path / "ds" / "stats.json").read_text())["boxes"]["train"]["voiture"] > 0


def test_build_dataset_masks_ignored_regions(tmp_path):
    p = _img(tmp_path / "seq" / "img00001.jpg", value=255)
    s = Sample(p, [(0, 0.5, 0.5, 0.2, 0.2)], "seq", "ua", ignore_regions=[(0, 0, 50, 20)])
    s2 = Sample(_img(tmp_path / "seq2" / "img00001.jpg"), [], "seq2", "ua")
    build_dataset([s, s2], tmp_path / "ds", CLASSES, val_ratio=0.5, seed=0)
    # deux séquences ont une image « img00001.jpg » : les noms de sortie ne doivent pas se percuter
    outs = sorted(q.name for q in (tmp_path / "ds" / "images").rglob("*.jpg"))
    assert outs == ["ua__seq2__img00001.jpg", "ua__seq__img00001.jpg"]
    img = cv2.imread(str(next((tmp_path / "ds" / "images").rglob("ua__seq__img00001.jpg"))))
    assert abs(int(img[5, 5, 0]) - 114) < 8 and img[80, 150, 0] > 240


def test_cvat_zip(tmp_path):
    _img(tmp_path / "f" / "a__f000001.jpg")
    (tmp_path / "f" / "a__f000001.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    z = export_cvat_yolo_zip(tmp_path / "f", CLASSES, tmp_path / "pre.zip")
    with zipfile.ZipFile(z) as zf:
        assert set(zf.namelist()) == {"obj.names", "obj.data", "train.txt", "obj_train_data/a__f000001.txt"}
        assert zf.read("obj.names").decode().split() == CLASSES


def test_single_video_dataset_warns(tmp_path):
    stats = build_dataset(_samples(tmp_path, ["seule"], per_group=10), tmp_path / "ds", CLASSES, val_ratio=0.2, seed=0)
    assert stats["images"]["val"] == 2 and stats["images"]["train"] == 8 and "warning" in stats
    assert len(list((tmp_path / "ds" / "labels" / "val").iterdir())) == 2


def test_read_visdrone_official_split_and_ignored(tmp_path, mapper):
    from vehicle_counter.finetune import read_visdrone

    root = tmp_path / "VisDrone2019-DET-val"
    _img(root / "images" / "0000001_02999_d_0000005.jpg", 200, 100)
    (root / "annotations").mkdir()
    (root / "annotations" / "0000001_02999_d_0000005.txt").write_text(
        "10,10,20,10,1,4,0,0\n"      # car -> voiture
        "40,10,20,10,1,7,0,0\n"      # tricycle -> triporteur
        "70,10,20,10,1,8,0,1\n"      # awning-tricycle -> triporteur
        "100,10,10,10,1,10,0,0\n"    # motor -> moto
        "120,10,10,20,1,1,0,0\n"     # pedestrian -> ignoré
        "0,80,50,20,0,0,0,0\n"       # ignored region -> masquée
        "150,50,20,20,1,11,0,0\n")   # others -> masquée
    (s,) = read_visdrone(root, mapper)
    assert s.split == "val" and s.group == "vd_0000001"
    assert [CLASSES[c] for c, *_ in s.boxes] == ["voiture", "triporteur", "triporteur", "moto"]
    assert s.boxes[0][1:] == pytest.approx((0.1, 0.15, 0.1, 0.1))
    assert s.ignore_regions == [(0.0, 80.0, 50.0, 100.0), (150.0, 50.0, 170.0, 70.0)]


def test_build_dataset_keeps_official_split(tmp_path):
    a = Sample(_img(tmp_path / "a.jpg"), [(0, 0.5, 0.5, 0.2, 0.2)], "vd_1", "visdrone", split="train")
    b = Sample(_img(tmp_path / "b.jpg"), [(0, 0.5, 0.5, 0.2, 0.2)], "vd_2", "visdrone", split="val")
    stats = build_dataset([a, b], tmp_path / "ds", CLASSES, val_ratio=0.5, seed=0)
    assert stats["images"]["train"] == 1 and stats["images"]["val"] == 1
    # séquence vd_1 à la fois en train et en val officiels : l'image de val repasse en train
    c = Sample(_img(tmp_path / "c.jpg"), [], "vd_1", "visdrone", split="val")
    stats = build_dataset([a, b, c], tmp_path / "ds2", CLASSES)
    assert stats["images"]["train"] == 2 and stats["images"]["val"] == 1 and stats["notes"]


def test_build_dataset_max_side(tmp_path):
    a = Sample(_img(tmp_path / "big.jpg", 2000, 1000), [(0, 0.5, 0.5, 0.2, 0.2)], "g1", "vd", split="train")
    b = Sample(_img(tmp_path / "small.jpg", 200, 100), [(0, 0.5, 0.5, 0.2, 0.2)], "g2", "vd", split="val")
    build_dataset([a, b], tmp_path / "ds", CLASSES, max_side=1280)
    big = cv2.imread(str(tmp_path / "ds" / "images" / "train" / "vd__g1__big.jpg"))
    assert big.shape[:2] == (640, 1280)
    assert cv2.imread(str(tmp_path / "ds" / "images" / "val" / "vd__g2__small.jpg")).shape[:2] == (100, 200)
