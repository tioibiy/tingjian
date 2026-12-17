const api = require('../../utils/api')
const snapshot = require('./evidence')
const {bird, affect, generation, annotation} = snapshot.metrics
const pct = (x, digits = 2) => (100 * x).toFixed(digits) + '%'
const group = (heading, headers, rows, note) => ({
  heading, headers, rows: rows.map(([label, left, right]) => ({label, left, right})), note
})
const compare = (label, oldValue, newValue) => ({
  label, oldValue: pct(oldValue), newValue: pct(newValue),
  oldWidth: 100 * oldValue, newWidth: 100 * newValue
})
const birdSets = [['预留声景', bird.soundscape], ['XC 历史测试', bird.historical_xc], ['外部事件', bird.external]]
const {internal_test: xc, external_test_all: ext} = bird.original
const {clean_selected: cat, selected_primary: aug, paired_f1: delta} = affect.cat_context
const dogTasks = [
  ['哈士奇唤醒度', affect.dog_husky_arousal], ['哈士奇效价', affect.dog_husky_valence],
  ['柴犬唤醒度', affect.dog_shiba_arousal], ['柴犬效价', affect.dog_shiba_valence]
]
const {base, trained} = generation.agreement
const ratio = v => v.matched + '/' + v.total
const {test_default: initial, test_selected: selected} = annotation
const panels = [
  {
    id: 'bird', name: '鸟鸣分类', headline: '预留声景中多认对了 40 段',
    score: '91 / 138', caption: '声景版首选命中',
    intro: '同一批录音覆盖 23 种鸟。原版有 51 次首选命中。声景版增加了 2,382 段训练样本，同时调整了分类器和分数融合方式。',
    bars: birdSets.map(([label, d]) => compare(label, d.release.accuracy, d.selected.accuracy)),
    legend: ['原版', '声景版'], chart: '鸟种首选命中率',
    foot: '统计包含模型暂缓判断的片段。声景版在预留录音中采纳 34 次判断，其中 33 次正确，覆盖率为 24.6%。',
    tables: [
      group('命中数与宏 F1', ['样本', '首选命中', '宏 F1'], birdSets.map(([label, d]) =>
        [label, d.release.correct + ' → ' + d.selected.correct, d.release.macro_f1.toFixed(3) + ' → ' + d.selected.macro_f1.toFixed(3)]),
      '箭头从原版指向声景版。两批历史评测分别含 614 段和 1,942 段，外部事件由人工给出时间边界。'),
      group('原版分类结果', ['正确率', '内部测试', '外部事件'],
        [['鸟种', pct(xc.species_accuracy), pct(ext.species_accuracy)], ['鸣叫类型', pct(xc.type_accuracy), pct(ext.type_accuracy)],
          ['两项同时正确', pct(xc.joint_accuracy), pct(ext.joint_accuracy)]],
        '原版按录音者和原音分组，覆盖 34 种鸟与 7 类鸣叫。声景版沿用原鸣叫类型分类器。'),
      group('稀有鸣叫核听', ['弱标注', '候选片段', '原录音'], [['警戒鸣叫', '103', '35'], ['兴奋鸣叫', '29', '3']],
        '兴奋鸣叫候选全部来自同一项目的红交嘴雀录音。核听结论单独保存。')
    ],
    target: 'soundscape', action: '听判断发生变化的两个片段',
    refs: ['latest', 'checks', 'confirm', 'external', 'bird-report', 'bird-selection', 'bird-metrics']
  },
  {
    id: 'affect', name: '猫犬识别', headline: '猫叫情境分类的宏 F1 略升',
    score: cat.macro_f1.toFixed(3) + ' → ' + aug.macro_f1.toFixed(3), caption: '按 11 个主人关联组等权平均',
    intro: '实验比较了 21 组输入处理方案。猫叫标签记录采集情境，例如等待食物。犬叫标签记录人对唤醒度与效价的评分。',
    foot: '加入噪声增强后，猫叫宏 F1 的差值为 +' + delta.delta.toFixed(3) + '。配对 95% 区间为 ' +
      delta.ci95[0].toFixed(3) + ' 至 +' + delta.ci95[1].toFixed(3) + '，区间跨过零，稳定收益有待独立样本验证。',
    tables: [
      group('原音分类正确率', ['任务', '原流程', '允许增强'],
        [['猫叫情境', pct(cat.accuracy, 1), pct(aug.accuracy, 1)]].concat(
          dogTasks.map(([label, d]) => [label, pct(d.clean_selected.accuracy, 1), pct(d.selected_primary.accuracy, 1)])),
        '四项犬叫任务的正确率持平或下降。表中数据来自已经查看过的开发划分，记录的是候选方案的表现。')
    ],
    target: 'identify', action: '用一段录音试试识别', refs: ['affect-v3', 'enhance', 'integration', 'overview']
  },
  {
    id: 'generation', name: '条件生成', headline: '同一条件下比较训练前后',
    score: generation.pairs + ' 对', caption: '31 种条件，每种使用两个固定种子',
    intro: '主模型用 1,145 段猫犬录音训练了 600 步。猫标签试验用 40 段训练了 100 步，另用 10 段做验证。',
    foot: '主实验将生成音频送回同一项目的识别器，统计识别结果与请求标签相同的次数。听感由独立盲听记录。',
    tables: [
      group('识别结果与请求标签一致的次数', ['任务', '训练前', '训练后'],
        [['猫情境', 'cat_context'], ['犬唤醒度', 'dog_arousal'], ['犬效价', 'dog_valence']].map(
          ([name, key]) => [name, ratio(base[key]), ratio(trained[key])]),
        '猫标签试验另有 20 对样例，采用独立的情绪和行为标签。'),
      group('四档微调强度', ['强度', '采样越界文件', '响度中位数'],
        generation.strengths.map(x => [String(x.strength), x.overrange_files + '/' + x.count, x.median_raw_lufs.toFixed(2) + ' LUFS']),
        '12 月 7 日已分析 248 次生成的 744 份文件。盲听素材按组匹配响度，分析时人工评分为 0 条。'),
      group('12 月 12 日的训练素材', ['通过技术检查', '首批核听', '建议时长'],
        [[generation.priority.queue + ' 条', generation.priority.first_batch + ' 条', generation.priority.first_batch_seconds + ' 秒']],
        '首批猫狗素材来自 26 位上传者。人工判断决定片段去留。')
    ],
    target: 'lora', action: '比较微调强度',
    refs: ['training-results', 'comparison', 'cat-labels', 'training-audit', 'site', 'strength', 'audio', 'checks']
  },
  {
    id: 'annotation', name: '混合标注', headline: '调整阈值后，事件 F1 提高',
    score: pct(selected.event.f1), caption: '冻结阈值后的事件 F1',
    intro: '75 条动物录音与 11 条背景声合成了 15 条混合录音。阈值在验证集上选定，再用 5 条测试录音核对。',
    chart: '与素材插入范围的一致性', legend: ['原始阈值', '冻结阈值'],
    bars: [
      compare('100 毫秒网格多标签 F1', initial.frame.f1, selected.frame.f1),
      compare('事件 F1，交并比至少 0.3', initial.event.f1, selected.event.f1),
      compare('多动物重叠标签召回率', initial.animal_overlap.recall, selected.animal_overlap.recall)
    ],
    foot: '插入区间包含动物发声时的自然停顿。评测衡量预测范围与插入范围的一致程度，具体发声边界由人工核听校正。',
    tables: [group('测试集事件计数', ['事件', '原始阈值', '冻结阈值'],
      [['正确匹配', 'tp'], ['误报', 'fp'], ['漏报', 'fn']].map(([name, k]) => [name, initial.event[k], selected.event[k]]),
      '同一时段可以有多种声音。标注页支持重叠事件，修改后可导出 JSON 或 CSV。')],
    target: 'annotate', action: '打开混合音频标注', refs: ['annotation', 'overview']
  }
]
function display(index) {
  const panel = panels[index]
  return {index, panel, refs: panel.refs.map(id => snapshot.sources[id]), expanded: false}
}
Page({
  data: Object.assign({tabs: panels.map(p => p.name), date: snapshot.date}, display(0)),
  onLoad(q) {
    const i = panels.findIndex(p => p.id === q.panel)
    if (i > 0) this.setData(display(i))
  },
  choose(e) {
    this.setData(display(+e.currentTarget.dataset.index))
    wx.pageScrollTo({scrollTop: 0, duration: 0})
  },
  toggle() { this.setData({expanded: !this.data.expanded}) },
  launch() {
    const target = this.data.panel.target
    const review = ['soundscape', 'lora'].includes(target)
    if (review) getApp().globalData.reviewKind = target
    wx.switchTab({url: '/pages/' + (review ? 'review' : target) + '/index'})
  },
  async exportRecords() {
    try { await api.exportFile('tingjian_experiments_20261212.json', snapshot) }
    catch (e) { wx.showToast({title: e.message || '保存失败', icon: 'none'}) }
  }
})
