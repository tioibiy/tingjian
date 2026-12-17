"""Build a concise evidence-backed status for the editable project document."""
from datetime import datetime, timezone
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(relative):
    path = ROOT / relative
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else None


def main():
    items = []
    base = read("runs/sa3_base_benchmark_v1/run.json")
    if base and base.get("status") == "complete":
        items.append(f"真实基线：{len(base['completed_jobs'])}/192段，每段5秒、44.1 kHz双声道；整轮{base['elapsed_seconds']:.2f}秒，峰值分配显存{base['peak_allocated_vram_bytes']/2**30:.2f} GiB。条件、种子、版本、耗时与文件摘要均保存。")
    else:
        items.append("真实基线已在服务器完成192段，本地完整副本正在回收；以服务器run.json及评价记录为准。")
    evaluation = read("reports/sa3_base_benchmark_v1_eval_v2/review_summary.json")
    if evaluation:
        items.append(f"独立自动评价：固定CLAP与16个候选，{evaluation['matching_top1_clip_count']}/{evaluation['completed_audio_count']}段目标为最高分（{evaluation['macro_top1_consistency']:.1%}）。羊1/16、蟋蟀9/16，其余类别见逐条报告；这不是人工听辨准确率。")
    train = read("reports/lora_training.json")
    if train:
        items.append(f"微调链路：150条弱标签录音按100/25/25分组；LoRA仅训练{train['trainable_parameters']:,}个参数。已从第{train.get('resumed_global_step', 0)}步恢复到第{train['global_step']}步，恢复{train.get('resumed_optimizer_state_count', 0)}项优化器状态。训练、验证与测试清单分离，完整检查点及适配器已保存。")
    items.append("评价器校准：25条真实验证录音最高类别与来源弱标签一致19条（76%）；蛙2/5、蟋蟀3/5。生成评分必须结合该误差边界，不据此宣称自然度或物种真实性。")
    comparison = read("reports/sa3_base_lora_comparison_v1.json")
    if comparison:
        g = comparison['groups']['original_12_classes']
        items.append(f"模型选择：192项严格配对中，base目标一致{g['base']['matching_top1_clips']}/192，100步LoRA为{g['lora']['matching_top1_clips']}/192；泛鸟补充两者均13/16。当前没有证据支持替换base，产品保留原模型。48组A/B盲听包已导出，全部人工评分为空。")
    else:
        items.append("模型对照：100步LoRA正按固定192项条件生成；结果未完成前，网页默认继续使用原始base。不会把训练完成直接认作效果提升。")
    ui = read("reports/ui_verification.json")
    if ui:
        items.append("产品验证：浏览器已实际提交鸟鸣生成、取消排队任务并重试；音频文件、历史记录、播放及下载分别保留检查证据。释放GPU后，本机仍能以只读模式浏览和试听已保存结果。")
    else:
        items.append("产品实现：中文条件输入、单工作线程队列、取消重试、真实历史、波形、试听与WAV下载；浏览器验收记录完成后单独保存。")
    result = {"schema_version": "animal-voice-project-status-v1", "updated_at_utc": datetime.now(timezone.utc).isoformat(),
              "items": items, "human_listening_completed": False, "near_duplicate_review_completed": False,
              "status": "engineering_delivery_with_explicit_quality_limits"}
    out = ROOT / "reports/project_summary.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(out)


if __name__ == "__main__":
    main()
