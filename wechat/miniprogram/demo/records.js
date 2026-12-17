// Real model outputs paired with the local PCM clips.
module.exports = {
  "records": {
    "bird": {
      "id": "0c9693ca46d5439bb23bdbbaafb84468",
      "kind": "recognize",
      "title": "鸟鸣声景版 · 示例",
      "status": "completed",
      "message": "处理完成",
      "created_at": "2026-12-13T12:21:07.982339+00:00",
      "request": {
        "animal": "bird",
        "breed": null,
        "model": "soundscape"
      },
      "audio_info": {
        "duration_seconds": 0.43,
        "sample_rate": 32000,
        "format": "FLAC",
        "channels": 1,
        "rms": 0.015417645563150832,
        "sha256": "2d650f7513b43be826af7eae280270e94c26f251eec998e408395b00f5302df0",
        "waveform": [
          20,
          19,
          18,
          31,
          29,
          40,
          45,
          46,
          50,
          45,
          45,
          49,
          54,
          47,
          46,
          58,
          54,
          51,
          58,
          63,
          57,
          64,
          60,
          56,
          50,
          100,
          58,
          54,
          60,
          69,
          54,
          45,
          43,
          39,
          39,
          47,
          41,
          44,
          40,
          32,
          33,
          31,
          27,
          26,
          25,
          29,
          26,
          27
        ],
        "source": {
          "credit": "Dominique Guillerme · XC817770 · CC BY-NC-SA 4.0",
          "recording": "https://xeno-canto.org/817770",
          "license": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
          "clip": "6.19 至 6.62 秒，截取后转为 PCM16 WAV",
          "annotation": "CEB v1.1 · CC BY 4.0 · https://zenodo.org/records/21821133"
        }
      },
      "result": {
        "summary": [
          {
            "title": "鸟种",
            "label": "暂不判断",
            "low_confidence": true,
            "threshold": 0.9999603727838595,
            "scores": [
              {
                "label": "Eurasian Treecreeper",
                "score": 0.9981211938090702,
                "code": "Certhia familiaris"
              },
              {
                "label": "Short-toed Treecreeper",
                "score": 0.0018776787327460043,
                "code": "Certhia brachydactyla"
              },
              {
                "label": "歐亞黑鶇",
                "score": 8.921729595885682e-07,
                "code": "Turdus merula"
              },
              {
                "label": "European Robin",
                "score": 6.480204302505035e-08,
                "code": "Erithacus rubecula"
              },
              {
                "label": "Redwing",
                "score": 5.7304685416204956e-08,
                "code": "Turdus iliacus"
              }
            ]
          },
          {
            "title": "鸣叫类型",
            "label": "联系鸣叫",
            "low_confidence": false,
            "threshold": 0.7805987453067103,
            "scores": [
              {
                "label": "联系鸣叫",
                "score": 0.9918524344541847,
                "code": "contact call"
              },
              {
                "label": "歌声",
                "score": 0.0041998111326547625,
                "code": "song"
              },
              {
                "label": "一般鸣叫",
                "score": 0.0011428286848156474,
                "code": "call"
              },
              {
                "label": "啄击鼓声",
                "score": 0.001005396570845654,
                "code": "drumming"
              },
              {
                "label": "警戒鸣叫",
                "score": 0.0009131500101852111,
                "code": "alarm call"
              }
            ]
          }
        ],
        "note": "候选分数用于排序，覆盖34个鸟种和7类鸣叫。联系鸣叫类标注，可能用于个体间保持联系。"
      },
      "finished_at": "2026-12-13T12:21:10.474265+00:00",
      "audio_url": "/demo/bird.wav",
      "audio_extension": "wav",
      "offline": true,
      "playback_info": {
        "duration_seconds": 0.43,
        "sample_rate": 32000,
        "format": "WAV",
        "channels": 1,
        "rms": 0.015417645563150832,
        "sha256": "d78acbafe679de80827aea93380c9010e71789d006c45422e5ffb0320d8a5d1c"
      }
    },
    "cat": {
      "id": "410ff513ac6b41c4818ebdfade42853a",
      "kind": "recognize",
      "title": "猫叫情境 · 示例",
      "status": "completed",
      "message": "处理完成",
      "created_at": "2026-12-13T12:21:07.997701+00:00",
      "request": {
        "animal": "cat",
        "breed": null,
        "model": "original"
      },
      "audio_info": {
        "duration_seconds": 2.2815,
        "sample_rate": 8000,
        "format": "WAV",
        "channels": 1,
        "rms": 0.08295917515790249,
        "sha256": "184201b66f3541ee0af064ede88e2e84730f24f3dd834d94b4afbd7ddb98f845",
        "waveform": [
          8,
          15,
          15,
          11,
          10,
          9,
          10,
          9,
          12,
          11,
          23,
          26,
          35,
          93,
          83,
          91,
          90,
          21,
          17,
          20,
          91,
          91,
          48,
          91,
          96,
          90,
          95,
          95,
          96,
          93,
          94,
          97,
          97,
          97,
          100,
          88,
          26,
          13,
          28,
          21,
          13,
          9,
          10,
          11,
          10,
          17,
          17,
          18
        ],
        "source": {
          "credit": "CatMeows · Ludovico 等 · MMM 2021 · 非商业科研用途",
          "recording": "https://zenodo.org/records/4008297",
          "clip": "B_ANI01_MC_FN_SIM01_101.wav"
        }
      },
      "result": {
        "summary": [
          {
            "title": "采集情境",
            "label": "主人在家梳毛",
            "scores": [
              {
                "label": "主人在家梳毛",
                "score": 0.5061402979789323
              },
              {
                "label": "等待食物",
                "score": 0.3473431049308238
              },
              {
                "label": "在陌生环境中独处",
                "score": 0.14651659709024395
              }
            ],
            "low_confidence": false
          }
        ],
        "note": "猫叫模型在三种采集情境间进行判断。"
      },
      "finished_at": "2026-12-13T12:21:15.224637+00:00",
      "audio_url": "/demo/cat.wav",
      "audio_extension": "wav",
      "offline": true,
      "playback_info": {
        "duration_seconds": 2.2815,
        "sample_rate": 8000,
        "format": "WAV",
        "channels": 1,
        "rms": 0.08295917515790249,
        "sha256": "fe4adabfcab2fe13b6392ff58f0c6c0ad719d6a8f7ab21348d83385f147c087a"
      }
    },
    "shiba": {
      "id": "dcd9b8d2b854447e9a3d3a9afb11cc53",
      "kind": "recognize",
      "title": "柴犬评分 · 示例",
      "status": "completed",
      "message": "处理完成",
      "created_at": "2026-12-13T12:21:08.014718+00:00",
      "request": {
        "animal": "dog",
        "breed": "shiba",
        "model": "original"
      },
      "audio_info": {
        "duration_seconds": 0.576,
        "sample_rate": 16000,
        "format": "WAV",
        "channels": 1,
        "rms": 0.0029173039362592424,
        "sha256": "63ff975944800560d732a517caf03af7cd3f78bb080de98a7030fa982bfbc7f5",
        "waveform": [
          22,
          20,
          28,
          31,
          21,
          22,
          48,
          69,
          81,
          83,
          87,
          77,
          53,
          42,
          29,
          24,
          23,
          22,
          20,
          29,
          29,
          21,
          24,
          22,
          23,
          21,
          28,
          84,
          96,
          100,
          98,
          90,
          77,
          53,
          39,
          30,
          29,
          34,
          29,
          25,
          23,
          23,
          25,
          32,
          25,
          23,
          20,
          23
        ],
        "source": {
          "credit": "EmotionalCanines · Dang 等 · ACM MM 2025 · CC BY-NC-SA 4.0",
          "recording": "https://github.com/tmdang1101/EmotionalCanines",
          "license": "https://creativecommons.org/licenses/by-nc-sa/4.0/"
        }
      },
      "result": {
        "summary": [
          {
            "title": "唤醒度",
            "label": "低唤醒",
            "low_confidence": false,
            "scores": [
              {
                "label": "低唤醒",
                "score": 0.8214081525391176
              },
              {
                "label": "中唤醒",
                "score": 0.10817498180357135
              },
              {
                "label": "高唤醒",
                "score": 0.0704168656573111
              }
            ]
          },
          {
            "title": "效价",
            "label": "中性",
            "low_confidence": true,
            "scores": [
              {
                "label": "负效价",
                "score": 0.24640083011538189
              },
              {
                "label": "中性",
                "score": 0.40866660538526606
              },
              {
                "label": "正效价",
                "score": 0.34493256449935217
              }
            ]
          }
        ],
        "note": "唤醒度和效价反映标注者对指定犬种声音的感受。"
      },
      "finished_at": "2026-12-13T12:21:21.983103+00:00",
      "audio_url": "/demo/shiba.wav",
      "audio_extension": "wav",
      "offline": true,
      "playback_info": {
        "duration_seconds": 0.576,
        "sample_rate": 16000,
        "format": "WAV",
        "channels": 1,
        "rms": 0.0029173039362592424,
        "sha256": "63ff975944800560d732a517caf03af7cd3f78bb080de98a7030fa982bfbc7f5"
      }
    },
    "husky": {
      "id": "b5b91be7f6c8428c864874df83e66c73",
      "kind": "recognize",
      "title": "哈士奇评分 · 示例",
      "status": "completed",
      "message": "处理完成",
      "created_at": "2026-12-13T12:21:08.006198+00:00",
      "request": {
        "animal": "dog",
        "breed": "husky",
        "model": "original"
      },
      "audio_info": {
        "duration_seconds": 2.624,
        "sample_rate": 16000,
        "format": "WAV",
        "channels": 1,
        "rms": 0.10591785886825204,
        "sha256": "41d07abc9e310ac63d5abb8c548af41ca0493463061aa9f6bdb5a4228434f296",
        "waveform": [
          22,
          38,
          62,
          89,
          96,
          86,
          100,
          74,
          76,
          74,
          59,
          50,
          50,
          48,
          50,
          62,
          59,
          53,
          53,
          60,
          61,
          49,
          50,
          50,
          50,
          53,
          51,
          43,
          54,
          54,
          49,
          46,
          49,
          60,
          46,
          39,
          45,
          40,
          40,
          32,
          34,
          43,
          39,
          32,
          28,
          23,
          24,
          25
        ],
        "source": {
          "credit": "EmotionalCanines · Dang 等 · ACM MM 2025 · CC BY-NC-SA 4.0",
          "recording": "https://github.com/tmdang1101/EmotionalCanines",
          "license": "https://creativecommons.org/licenses/by-nc-sa/4.0/"
        }
      },
      "result": {
        "summary": [
          {
            "title": "唤醒度",
            "label": "中唤醒",
            "low_confidence": true,
            "scores": [
              {
                "label": "低唤醒",
                "score": 0.31157355758074745
              },
              {
                "label": "中唤醒",
                "score": 0.36863159615421
              },
              {
                "label": "高唤醒",
                "score": 0.31979484626504256
              }
            ]
          },
          {
            "title": "效价",
            "label": "中性",
            "low_confidence": true,
            "scores": [
              {
                "label": "负效价",
                "score": 0.28188892007782035
              },
              {
                "label": "中性",
                "score": 0.4332654130793811
              },
              {
                "label": "正效价",
                "score": 0.28484566684279855
              }
            ]
          }
        ],
        "note": "唤醒度和效价反映标注者对指定犬种声音的感受。"
      },
      "finished_at": "2026-12-13T12:21:20.527602+00:00",
      "audio_url": "/demo/husky.wav",
      "audio_extension": "wav",
      "offline": true,
      "playback_info": {
        "duration_seconds": 2.624,
        "sample_rate": 16000,
        "format": "WAV",
        "channels": 1,
        "rms": 0.10591785886825204,
        "sha256": "41d07abc9e310ac63d5abb8c548af41ca0493463061aa9f6bdb5a4228434f296"
      }
    }
  },
  "coverage": [
    {
      "name": "林鷚",
      "latin": "Anthus trivialis",
      "types": "歌声 13段、飞行鸣叫 8段"
    },
    {
      "name": "European Goldfinch",
      "latin": "Carduelis carduelis",
      "types": "歌声 10段、飞行鸣叫 44段"
    },
    {
      "name": "Short-toed Treecreeper",
      "latin": "Certhia brachydactyla",
      "types": "歌声 11段、联系鸣叫 13段"
    },
    {
      "name": "Eurasian Treecreeper",
      "latin": "Certhia familiaris",
      "types": "联系鸣叫 18段、歌声 12段"
    },
    {
      "name": "European Greenfinch",
      "latin": "Chloris chloris",
      "types": "飞行鸣叫 28段、歌声 34段"
    },
    {
      "name": "臘嘴雀",
      "latin": "Coccothraustes coccothraustes",
      "types": "飞行鸣叫 44段、联系鸣叫 14段"
    },
    {
      "name": "Common Raven",
      "latin": "Corvus corax",
      "types": "联系鸣叫 28段、飞行鸣叫 33段"
    },
    {
      "name": "Eurasian Blue Tit",
      "latin": "Cyanistes caeruleus",
      "types": "歌声 39段、联系鸣叫 50段"
    },
    {
      "name": "Great Spotted Woodpecker",
      "latin": "Dendrocopos major",
      "types": "啄击鼓声 12段、联系鸣叫 2段"
    },
    {
      "name": "Yellowhammer",
      "latin": "Emberiza citrinella",
      "types": "歌声 19段、联系鸣叫 10段"
    },
    {
      "name": "European Robin",
      "latin": "Erithacus rubecula",
      "types": "歌声 64段、联系鸣叫 24段、飞行鸣叫 2段"
    },
    {
      "name": "Common Chaffinch",
      "latin": "Fringilla coelebs",
      "types": "歌声 55段、联系鸣叫 57段、飞行鸣叫 11段"
    },
    {
      "name": "花雀",
      "latin": "Fringilla montifringilla",
      "types": "歌声 19段、飞行鸣叫 6段、联系鸣叫 18段"
    },
    {
      "name": "松鴉",
      "latin": "Garrulus glandarius",
      "types": "一般鸣叫 27段、联系鸣叫 15段"
    },
    {
      "name": "紅交嘴雀",
      "latin": "Loxia curvirostra",
      "types": "兴奋相关鸣叫 14段、飞行鸣叫 18段、歌声 12段"
    },
    {
      "name": "Great Tit",
      "latin": "Parus major",
      "types": "联系鸣叫 89段、歌声 59段"
    },
    {
      "name": "煤山雀",
      "latin": "Periparus ater",
      "types": "歌声 39段、联系鸣叫 19段、互动鸣叫 · 仅训练 6段"
    },
    {
      "name": "嘰喳柳鶯",
      "latin": "Phylloscopus collybita",
      "types": "歌声 39段、联系鸣叫 30段"
    },
    {
      "name": "綠啄木",
      "latin": "Picus canus",
      "types": "啄击鼓声 8段、歌声 3段"
    },
    {
      "name": "Willow Tit",
      "latin": "Poecile montanus",
      "types": "歌声 16段、联系鸣叫 16段"
    },
    {
      "name": "Marsh Tit",
      "latin": "Poecile palustris",
      "types": "联系鸣叫 21段、歌声 28段"
    },
    {
      "name": "Dunnock",
      "latin": "Prunella modularis",
      "types": "飞行鸣叫 19段、歌声 23段"
    },
    {
      "name": "Common Firecrest",
      "latin": "Regulus ignicapilla",
      "types": "歌声 14段、联系鸣叫 5段"
    },
    {
      "name": "戴菊鳥",
      "latin": "Regulus regulus",
      "types": "歌声 12段、联系鸣叫 15段"
    },
    {
      "name": "茶腹鳾",
      "latin": "Sitta europaea",
      "types": "联系鸣叫 14段、歌声 18段"
    },
    {
      "name": "黃雀",
      "latin": "Spinus spinus",
      "types": "飞行鸣叫 37段、歌声 15段、联系鸣叫 28段"
    },
    {
      "name": "歐洲椋鳥",
      "latin": "Sturnus vulgaris",
      "types": "歌声 15段、联系鸣叫 6段"
    },
    {
      "name": "Eurasian Blackcap",
      "latin": "Sylvia atricapilla",
      "types": "歌声 39段、联系鸣叫 9段"
    },
    {
      "name": "鷦鷯",
      "latin": "Troglodytes troglodytes",
      "types": "歌声 35段、联系鸣叫 22段"
    },
    {
      "name": "Redwing",
      "latin": "Turdus iliacus",
      "types": "歌声 8段、联系鸣叫 9段、飞行鸣叫 22段"
    },
    {
      "name": "歐亞黑鶇",
      "latin": "Turdus merula",
      "types": "警戒鸣叫 18段、歌声 39段、飞行鸣叫 11段、联系鸣叫 3段"
    },
    {
      "name": "Song Thrush",
      "latin": "Turdus philomelos",
      "types": "飞行鸣叫 4段、歌声 30段"
    },
    {
      "name": "Fieldfare",
      "latin": "Turdus pilaris",
      "types": "联系鸣叫 7段、飞行鸣叫 20段"
    },
    {
      "name": "Mistle Thrush",
      "latin": "Turdus viscivorus",
      "types": "歌声 19段、飞行鸣叫 21段"
    }
  ]
}
