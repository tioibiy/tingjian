module.exports = {
  "created_at": "2026-12-13T12:23:42.618843+00:00",
  "audio": {
    "source_sha256": "14d044f68a860807bcfdbac5acc51b7065da7bad86e083fe5dadd32de2acb108",
    "source_name": "annotation.wav",
    "source_bytes": 256044,
    "playback_path": "/demo/annotation.mp3",
    "playback_sha256": "2fcdc1e0272806a307e52ff215d53588a017eb5ef983804bdb19841d6675edc2",
    "conversion": "16 kHz mono MP3 at 64 kbps, 128000 decoded samples, zero sample alignment offset"
  },
  "duration_seconds": 8.0,
  "sample_rate": 16000,
  "channels": 1,
  "events": [
    {
      "start_seconds": 0.0,
      "end_seconds": 3.52,
      "label": "cricket",
      "display_name": "蟋蟀鸣叫",
      "category": "animal",
      "score": 0.2911381423473358,
      "confidence": 0.2911381423473358,
      "peak_score": 0.34064069390296936,
      "score_type": "uncalibrated_model_activation",
      "source": "model",
      "id": "event_00001"
    },
    {
      "start_seconds": 0.0,
      "end_seconds": 3.52,
      "label": "insect",
      "display_name": "昆虫声",
      "category": "animal",
      "score": 0.3165074586868286,
      "confidence": 0.3165074586868286,
      "peak_score": 0.357467919588089,
      "score_type": "uncalibrated_model_activation",
      "source": "model",
      "id": "event_00002"
    },
    {
      "start_seconds": 3.52,
      "end_seconds": 3.84,
      "label": "unknown",
      "display_name": "未识别声",
      "category": "unknown",
      "score": null,
      "confidence": null,
      "score_type": "energy_heuristic_not_class_probability",
      "source": "activity_heuristic",
      "id": "event_00003"
    },
    {
      "start_seconds": 3.84,
      "end_seconds": 6.08,
      "label": "dog",
      "display_name": "狗叫",
      "category": "animal",
      "score": 0.3475325405597687,
      "confidence": 0.3475325405597687,
      "peak_score": 0.5120599865913391,
      "score_type": "uncalibrated_model_activation",
      "source": "model",
      "id": "event_00004"
    },
    {
      "start_seconds": 6.08,
      "end_seconds": 8.0,
      "label": "unknown",
      "display_name": "未识别声",
      "category": "unknown",
      "score": null,
      "confidence": null,
      "score_type": "energy_heuristic_not_class_probability",
      "source": "activity_heuristic",
      "id": "event_00005"
    }
  ],
  "model": {
    "status": "ready",
    "name": "PANNs Cnn14_DecisionLevelMax",
    "device": "cpu",
    "checkpoint_sha256": "dd3b4043a87d4ec13df8082c0fcfee3fb5084151808e47e060987a95eabdd142",
    "checkpoint_md5": "70539c43c18b6a289b3199c503a82c5a",
    "published_md5_verified": true,
    "labels_sha256": "cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429",
    "source_url": "https://github.com/qiuqiangkong/audioset_tagging_cnn",
    "checkpoint_url": "https://zenodo.org/records/3987831/files/Cnn14_DecisionLevelMax_mAP%3D0.385.pth?download=1",
    "native_stride_seconds": 0.32,
    "export_grid_seconds": 0.01,
    "weak_clip_label_training": true,
    "safe_weights_only_load": true,
    "versions": {
      "torch": "2.8.0+cpu",
      "numpy": "2.2.6",
      "scipy": "1.15.3",
      "soundfile": "0.14.0"
    }
  },
  "config_sha256": "3fa5fc384a87779f0b4d91dcc0d6c83863fe25f71c9f389cee3cec0d08694944",
  "method": {
    "multilabel": true,
    "independent_hysteresis": true,
    "export_grid_seconds": 0.01,
    "native_stride_seconds": 0.32,
    "chunk_seconds": 8.0,
    "context_seconds": 2.56,
    "human_review_completed": false
  },
  "sources": [
    {
      "author": "digitil",
      "title": "crkts3b.wav",
      "source_url": "https://freesound.org/people/digitil/sounds/23129/",
      "license": "CC0",
      "license_url": "http://creativecommons.org/publicdomain/zero/1.0/"
    },
    {
      "author": "txispun",
      "title": "ladrido2.wav",
      "source_url": "https://freesound.org/people/txispun/sounds/72538/",
      "license": "CC0",
      "license_url": "http://creativecommons.org/publicdomain/zero/1.0/"
    },
    {
      "author": "dobroide",
      "title": "20070325.croak.00.wav",
      "source_url": "https://freesound.org/people/dobroide/sounds/32797/",
      "license": "CC-BY",
      "license_url": "http://creativecommons.org/licenses/by/3.0/"
    },
    {
      "author": "D W",
      "title": "Rain on Roof Loop",
      "source_url": "https://freesound.org/people/D%20W/sounds/136691/",
      "license": "CC-BY",
      "license_url": "http://creativecommons.org/licenses/by/3.0/"
    }
  ],
  "clip": {
    "name": "train_01.wav",
    "start_seconds": 6.72,
    "end_seconds": 14.72,
    "sha256": "4a088320464b44ec0920c29c0cd4432628023b31a3e452ef505268cfb78cb2dc",
    "transform": "Mixed original FSD50K and background recordings, cropped, resampled to 16 kHz and quantized as PCM16."
  },
  "tags": [
    [
      "狗叫",
      "animal"
    ],
    [
      "猫叫",
      "animal"
    ],
    [
      "牛叫",
      "animal"
    ],
    [
      "羊叫",
      "animal"
    ],
    [
      "山羊或咩叫",
      "animal"
    ],
    [
      "猪叫",
      "animal"
    ],
    [
      "马叫",
      "animal"
    ],
    [
      "鸡鸣",
      "animal"
    ],
    [
      "鸭叫",
      "animal"
    ],
    [
      "乌鸦叫",
      "animal"
    ],
    [
      "鸟鸣",
      "animal"
    ],
    [
      "蛙叫",
      "animal"
    ],
    [
      "蟋蟀鸣叫",
      "animal"
    ],
    [
      "昆虫声",
      "animal"
    ],
    [
      "风声",
      "environment"
    ],
    [
      "雨声",
      "environment"
    ],
    [
      "水声",
      "environment"
    ],
    [
      "雷声",
      "environment"
    ],
    [
      "道路交通声",
      "environment"
    ],
    [
      "发动机声",
      "environment"
    ],
    [
      "燃烧声",
      "environment"
    ],
    [
      "人声",
      "human"
    ],
    [
      "音乐",
      "music"
    ]
  ]
}
