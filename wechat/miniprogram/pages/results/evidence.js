// Offline snapshots from the linked project files. SHA-256 values identify the source revisions.
module.exports = {
  "date": "2026-12-12",
  "sources": {
    "training-results": {
      "label": "条件训练与配对结果",
      "source": "animal-sound-studio/reports/RESULTS.md",
      "sha256": "f718dc10c1887d2222a4ee940cb6378f93b12c015f5ff8cd31921ab54f9fa4d5"
    },
    "comparison": {
      "label": "主实验 42 对完整记录",
      "source": "animal-sound-studio/reports/comparison.json",
      "sha256": "6198d9c16de9f976e07b6400e883406c34315ceec0922ea44fcd5f5761a7a430"
    },
    "cat-labels": {
      "label": "猫标签试验 20 对完整记录",
      "source": "animal-sound-studio/reports/cat_emotion_comparison.json",
      "sha256": "1d5f084dea43e8ad395215f27f2ce74e2109d2af94212982fbb97f7940c852a7"
    },
    "training-audit": {
      "label": "训练、权重与音频审计",
      "source": "animal-sound-studio/reports/final_audit.json",
      "sha256": "f30b8e26c1c2aac052d85ff36a6416cd2a085e42db2381c29afd000193ecefc8"
    },
    "integration": {
      "label": "统一工作台集成验证",
      "source": "animal-sound-studio/reports/system_verification.json",
      "sha256": "36f88b73ce0cde76171d3ae07811260090f4969d9117e3b55e036280c15b8ed1"
    },
    "bird-report": {
      "label": "鸟鸣分类完整报告",
      "source": "bird-call-lab/reports/final_report.md",
      "sha256": "8eefd47f6954e10ed5b38e912e213c21f80e7eb6691cceca3ceee65c4a09e4e0"
    },
    "bird-selection": {
      "label": "鸟鸣验证集选模记录",
      "source": "bird-call-lab/reports/selection.json",
      "sha256": "120df57dcc83f01fb1ec701ebd9e4e97077c51269c915f58a82fd2b6a28a7aba"
    },
    "bird-metrics": {
      "label": "鸟鸣内部与外部指标复算",
      "source": "deliverables/bird-call-lab-repro-20261025/reproduction_outputs/metrics_recount.json",
      "sha256": "f4657c5f7be14db403abe8bf8c773cfffbc00f7241aa7d35622bb204820e2664"
    },
    "affect-v3": {
      "label": "输入增强实验结论",
      "source": "reports/affect_augmentation_v3/conclusion.json",
      "sha256": "cd827ec986b0b63b2231cdd4f08d23e35bad31077ba5c1de122ed941b53cb977"
    },
    "annotation": {
      "label": "混合录音标注基准",
      "source": "reports/annotation_benchmark_v1/benchmark.json",
      "sha256": "cdfb5d9c03192f0cffe487840366dbd7817d52a1c00f2d24f46729f6e4c19187"
    },
    "site": {
      "label": "阶段展示数据",
      "source": "sites/tingjian-showcase-20261116/dist/data.json",
      "sha256": "2c284a6806931722d83aa83832f23e3e3fdd32a55ed0cbf21579be48a8d2c7f9"
    },
    "overview": {
      "label": "阶段展示实验说明",
      "source": "sites/tingjian-showcase-20261116/dist/index.html",
      "sha256": "6f5bf8ecf33325ffcf68c55aee4e6cd1a63ec0c73843e383e43631c7cf6cb39c"
    },
    "latest": {
      "label": "12月12日实验记录",
      "source": "reports/data_iteration_v4/REPORT.md",
      "sha256": "4e097eeaa77769704bc7e6b16a5a89e6657df5a8bf927522c4cb81d597e5c3d0"
    },
    "checks": {
      "label": "声景与核听清单",
      "source": "reports/data_iteration_v4/status.json",
      "sha256": "a816b1b9cac0b5713b3a10b9008d04824166ba437a179ed3debd81ef6583afbc"
    },
    "confirm": {
      "label": "声景确认与XC复测",
      "source": "bird-call-lab/runs/ceb_soundscape_species_v1/confirmation.json",
      "sha256": "ba7806e67fedad141598658efebac3b5ea52d58fe14a65b1067ffc4fe4c215da"
    },
    "external": {
      "label": "鸟鸣外部事件复测",
      "source": "bird-call-lab/runs/ceb_soundscape_species_v1/external_regression.json",
      "sha256": "c876e8a4ba6c1db9a7fa7fa747f4f205419df6ef2e4bb5d17b1be31f69cb0b1c"
    },
    "enhance": {
      "label": "输入增强逐任务指标",
      "source": "reports/affect_augmentation_v3/summary.json",
      "sha256": "3fc7f5d7ae4715f4ab3e93fcac0dec12923124a35955f1c68c14a22865505e89"
    },
    "strength": {
      "label": "微调强度分析",
      "source": "reports/lora_strength_v3/analysis.json",
      "sha256": "23b9ca08c97d9cec9385f3a05f2d80ca39a1189bfeb34dcb13bc040a3d89f120"
    },
    "audio": {
      "label": "听感比较记录",
      "source": "reports/lora_strength_v3/REPORT.md",
      "sha256": "18c14eb5b42b6b5164a3f96e3d904ce96c0b55d3bb451ce6390fe8a62c1c32cb"
    }
  },
  "metrics": {
    "bird": {
      "soundscape": {
        "release": {
          "n": 138,
          "correct": 51,
          "accuracy": 0.3695652173913043,
          "species_present": 23,
          "macro_f1": 0.3449147320749563,
          "accepted": 42,
          "accepted_correct": 29
        },
        "selected": {
          "n": 138,
          "correct": 91,
          "accuracy": 0.6594202898550725,
          "species_present": 23,
          "macro_f1": 0.6528977407188238,
          "accepted": 34,
          "accepted_correct": 33
        }
      },
      "historical_xc": {
        "release": {
          "n": 614,
          "correct": 422,
          "accuracy": 0.6872964169381107,
          "species_present": 34,
          "macro_f1": 0.6767908406926675,
          "accepted": 374,
          "accepted_correct": 336
        },
        "selected": {
          "n": 614,
          "correct": 466,
          "accuracy": 0.758957654723127,
          "species_present": 34,
          "macro_f1": 0.7554262339057831,
          "accepted": 275,
          "accepted_correct": 266
        }
      },
      "external": {
        "release": {
          "n": 1942,
          "correct": 751,
          "accuracy": 0.3867147270854789,
          "species_present": 46,
          "macro_f1": 0.19880656749904418,
          "accepted": 780,
          "accepted_correct": 456,
          "joint_correct": 630,
          "type_correct": 1483
        },
        "selected": {
          "n": 1942,
          "correct": 882,
          "accuracy": 0.45417095777548916,
          "species_present": 46,
          "macro_f1": 0.2499284182863105,
          "accepted": 348,
          "accepted_correct": 231,
          "joint_correct": 724,
          "type_correct": 1483
        }
      },
      "original": {
        "internal_test": {
          "events": 614,
          "source_groups": 69,
          "species_accuracy": 0.6872964169381107,
          "type_accuracy": 0.742671009771987,
          "joint_accuracy": 0.5553745928338762
        },
        "external_test_all": {
          "events": 1942,
          "source_groups": 143,
          "species_accuracy": 0.3867147270854789,
          "type_accuracy": 0.7636457260556128,
          "joint_accuracy": 0.32440782698249226,
          "global_majority_type_accuracy": 0.7621009268795057,
          "global_majority_type": "song"
        }
      },
      "rare": {
        "clips": 132,
        "parents": 38,
        "projects": {
          "TR019": 3,
          "TR020": 129
        }
      }
    },
    "affect": {
      "cat_context": {
        "clean_selected": {
          "accuracy": 0.6220769118690458,
          "macro_f1": 0.5844594223437848
        },
        "selected_primary": {
          "accuracy": 0.6377445141094442,
          "macro_f1": 0.6135961838795634
        },
        "paired_f1": {
          "delta": 0.0291367615357786,
          "ci95": [
            -0.026240453150104957,
            0.09310274837263238
          ]
        }
      },
      "dog_husky_arousal": {
        "clean_selected": {
          "accuracy": 0.45918367346938777,
          "macro_f1": 0.45897550604171483
        },
        "selected_primary": {
          "accuracy": 0.44897959183673475,
          "macro_f1": 0.4479361014572283
        }
      },
      "dog_husky_valence": {
        "clean_selected": {
          "accuracy": 0.4693877551020409,
          "macro_f1": 0.46702718292594997
        },
        "selected_primary": {
          "accuracy": 0.4081632653061225,
          "macro_f1": 0.399519994092235
        }
      },
      "dog_shiba_arousal": {
        "clean_selected": {
          "accuracy": 0.5204081632653061,
          "macro_f1": 0.5133247600194586
        },
        "selected_primary": {
          "accuracy": 0.5204081632653061,
          "macro_f1": 0.5182757364920553
        }
      },
      "dog_shiba_valence": {
        "clean_selected": {
          "accuracy": 0.4693877551020409,
          "macro_f1": 0.4686667671742299
        },
        "selected_primary": {
          "accuracy": 0.4693877551020409,
          "macro_f1": 0.4682084799731858
        }
      }
    },
    "generation": {
      "generation_count": 248,
      "groups": 62,
      "source_audio_verified": 744,
      "matched_audio_verified": 310,
      "original_comparison_audio_verified": 124,
      "human_ratings_count": 0,
      "pairs": 62,
      "agreement": {
        "base": {
          "cat_context": {
            "matched": 3,
            "total": 6,
            "fraction": 0.5
          },
          "dog_arousal": {
            "matched": 12,
            "total": 36,
            "fraction": 0.3333333333333333
          },
          "dog_valence": {
            "matched": 14,
            "total": 36,
            "fraction": 0.3888888888888889
          }
        },
        "trained": {
          "cat_context": {
            "matched": 2,
            "total": 6,
            "fraction": 0.3333333333333333
          },
          "dog_arousal": {
            "matched": 14,
            "total": 36,
            "fraction": 0.3888888888888889
          },
          "dog_valence": {
            "matched": 14,
            "total": 36,
            "fraction": 0.3888888888888889
          }
        }
      },
      "strengths": [
        {
          "strength": 0.0,
          "count": 62,
          "overrange_files": 24,
          "median_raw_lufs": -15.373810048467679,
          "median_energy_above_8khz_fraction": 0.0008769175883085825
        },
        {
          "strength": 0.25,
          "count": 62,
          "overrange_files": 25,
          "median_raw_lufs": -15.07020592006838,
          "median_energy_above_8khz_fraction": 0.0009871783323845856
        },
        {
          "strength": 0.5,
          "count": 62,
          "overrange_files": 24,
          "median_raw_lufs": -15.040835037802378,
          "median_energy_above_8khz_fraction": 0.0010954080092905579
        },
        {
          "strength": 1.0,
          "count": 62,
          "overrange_files": 23,
          "median_raw_lufs": -15.080065260560632,
          "median_energy_above_8khz_fraction": 0.001807278812077129
        }
      ],
      "priority": {
        "first_batch": 26,
        "first_batch_seconds": 82.56,
        "queue": 234
      }
    },
    "annotation": {
      "mixture_count": 15,
      "native_temporal_stride_seconds": 0.32,
      "test_used_for_tuning": false,
      "human_review_completed": false,
      "test_default": {
        "frame": {
          "tp": 188,
          "fp": 65,
          "fn": 1838,
          "precision": 0.7430830039525692,
          "recall": 0.09279368213228036,
          "f1": 0.16498464238701185
        },
        "event": {
          "tp": 3,
          "fp": 12,
          "fn": 27,
          "precision": 0.2,
          "recall": 0.1,
          "f1": 0.13333333333333333
        },
        "event_iou_threshold": 0.3,
        "frame_step_seconds": 0.1,
        "animal_overlap": {
          "true_positive_label_frames": 96,
          "reference_label_frames": 652,
          "overlap_frame_count": 326,
          "recall": 0.147239263803681
        },
        "count": 5
      },
      "test_selected": {
        "frame": {
          "tp": 304,
          "fp": 87,
          "fn": 1722,
          "precision": 0.7774936061381074,
          "recall": 0.15004935834155972,
          "f1": 0.2515515101365329
        },
        "event": {
          "tp": 8,
          "fp": 14,
          "fn": 22,
          "precision": 0.36363636363636365,
          "recall": 0.26666666666666666,
          "f1": 0.3076923076923077
        },
        "event_iou_threshold": 0.3,
        "frame_step_seconds": 0.1,
        "animal_overlap": {
          "true_positive_label_frames": 159,
          "reference_label_frames": 652,
          "overlap_frame_count": 326,
          "recall": 0.24386503067484663
        },
        "count": 5
      }
    }
  }
}
