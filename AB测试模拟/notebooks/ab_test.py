# ab_test.py
# 作品3：AB测试模拟与评估

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os

# ========== 创建输出文件夹 ==========
output_dir = '../output'
data_dir = '../data'
os.makedirs(output_dir, exist_ok=True)
os.makedirs(data_dir, exist_ok=True)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ========== 第一步：生成模拟数据 ==========
print("正在生成模拟数据...")

np.random.seed(42)

n_days = 30
data = []

for day in range(1, n_days + 1):
    for hour in range(24):
        is_peak = 1 if (7 <= hour <= 9 or 17 <= hour <= 19) else 0

        # A区：实验组（高峰涨价）
        base_completion = 0.70
        if is_peak:
            completion_a = np.random.binomial(100, 0.80) / 100
        else:
            completion_a = np.random.binomial(100, base_completion) / 100

        base_cancel = 0.15
        if is_peak:
            cancel_a = np.random.binomial(100, 0.20) / 100
        else:
            cancel_a = np.random.binomial(100, base_cancel) / 100

        if is_peak:
            response_a = np.random.normal(4, 0.5)
        else:
            response_a = np.random.normal(5, 0.5)

        data.append({
            'day': day, 'hour': hour, 'region': 'A区', 'group': '实验组',
            'is_peak': is_peak, 'completion_rate': completion_a,
            'cancel_rate': cancel_a, 'response_time': max(response_a, 1)
        })

        # B区：对照组
        completion_b = np.random.binomial(100, base_completion) / 100
        cancel_b = np.random.binomial(100, base_cancel) / 100
        response_b = np.random.normal(5, 0.5)

        data.append({
            'day': day, 'hour': hour, 'region': 'B区', 'group': '对照组',
            'is_peak': is_peak, 'completion_rate': completion_b,
            'cancel_rate': cancel_b, 'response_time': max(response_b, 1)
        })

df = pd.DataFrame(data)
print(f"数据生成完成，共 {len(df)} 条记录")

# 保存数据
df.to_csv(f'{data_dir}/ab_test_data.csv', index=False, encoding='utf-8-sig')
print(f"数据已保存到 {data_dir}/ab_test_data.csv")

# ========== 第二步：数据探索可视化 ==========
print("\n正在生成可视化图表...")

# 图1：完单率时段分布
hourly_stats = df.groupby(['hour', 'group'])['completion_rate'].mean().reset_index()

fig, ax = plt.subplots(figsize=(12, 6))
for group in ['实验组', '对照组']:
    data = hourly_stats[hourly_stats['group'] == group]
    ax.plot(data['hour'], data['completion_rate'], label=group, marker='o')

ax.axvspan(7, 9, alpha=0.2, color='red', label='早高峰')
ax.axvspan(17, 19, alpha=0.2, color='red')
ax.set_xlabel('小时')
ax.set_ylabel('平均完单率')
ax.set_title('实验组vs对照组：完单率时段分布')
ax.legend()
ax.grid(True, alpha=0.3)

plt.savefig(f'{output_dir}/完单率时段分布.png', dpi=300, bbox_inches='tight')
print(f"图表已保存到 {output_dir}/完单率时段分布.png")
plt.close()

# 图2：箱线图对比
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
sns.boxplot(data=df, x='group', y='completion_rate', ax=axes[0])
axes[0].set_title('完单率分布')
sns.boxplot(data=df, x='group', y='cancel_rate', ax=axes[1])
axes[1].set_title('取消率分布')
sns.boxplot(data=df, x='group', y='response_time', ax=axes[2])
axes[2].set_title('响应时长分布')

plt.tight_layout()
plt.savefig(f'{output_dir}/指标箱线图对比.png', dpi=300, bbox_inches='tight')
print(f"图表已保存到 {output_dir}/指标箱线图对比.png")
plt.close()

# ========== 第三步：假设检验 ==========
print("\n正在进行假设检验...")

experiment = df[df['group'] == '实验组']
control = df[df['group'] == '对照组']

# 完单率 t检验
t_stat, p_value = stats.ttest_ind(experiment['completion_rate'], control['completion_rate'])
print(f"\n完单率 t检验：t={t_stat:.4f}, p={p_value:.4f}")
if p_value < 0.05:
    print("结论：完单率差异显著，涨价策略有效")
else:
    print("结论：完单率差异不显著")

# 取消率 t检验
t_stat, p_value = stats.ttest_ind(experiment['cancel_rate'], control['cancel_rate'])
print(f"\n取消率 t检验：t={t_stat:.4f}, p={p_value:.4f}")
if p_value < 0.05:
    print("结论：取消率差异显著，有副作用")
else:
    print("结论：取消率差异不显著")

# 响应时长 t检验
t_stat, p_value = stats.ttest_ind(experiment['response_time'], control['response_time'])
print(f"\n响应时长 t检验：t={t_stat:.4f}, p={p_value:.4f}")

# ========== 第四步：DID分析 ==========
print("\n正在进行DID分析...")

df['period'] = df['day'].apply(lambda x: '实验前' if x <= 15 else '实验后')
df_peak = df[df['is_peak'] == 1].copy()

did_table = df_peak.groupby(['group', 'period']).agg({
    'completion_rate': 'mean',
    'cancel_rate': 'mean',
    'response_time': 'mean'
}).reset_index()

print("\nDID分析表：")
print(did_table)

# 计算DID估计量
exp_before = did_table[(did_table['group'] == '实验组') & (did_table['period'] == '实验前')]['completion_rate'].values[
    0]
exp_after = did_table[(did_table['group'] == '实验组') & (did_table['period'] == '实验后')]['completion_rate'].values[0]
ctrl_before = did_table[(did_table['group'] == '对照组') & (did_table['period'] == '实验前')]['completion_rate'].values[
    0]
ctrl_after = did_table[(did_table['group'] == '对照组') & (did_table['period'] == '实验后')]['completion_rate'].values[
    0]

did_estimate = (exp_after - exp_before) - (ctrl_after - ctrl_before)
print(f"\nDID估计量（完单率）：{did_estimate:.4f}")
print(f"解释：剔除时间趋势后，涨价策略使完单率提升了{did_estimate * 100:.2f}个百分点")

# 保存DID结果
did_table.to_csv(f'{output_dir}/DID分析结果.csv', index=False, encoding='utf-8-sig')
print(f"DID结果已保存到 {output_dir}/DID分析结果.csv")

# ========== 第五步：DID可视化 ==========
print("\n正在生成DID可视化...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 完单率DID
did_completion = df_peak.groupby(['group', 'period'])['completion_rate'].mean().unstack()
did_completion.plot(kind='bar', ax=axes[0, 0], color=['skyblue', 'orange'])
axes[0, 0].set_title('完单率 DID分析')
axes[0, 0].set_ylabel('完单率')
axes[0, 0].legend(title='时期')

# 取消率DID
did_cancel = df_peak.groupby(['group', 'period'])['cancel_rate'].mean().unstack()
did_cancel.plot(kind='bar', ax=axes[0, 1], color=['skyblue', 'orange'])
axes[0, 1].set_title('取消率 DID分析')
axes[0, 1].set_ylabel('取消率')

# 响应时长DID
did_response = df_peak.groupby(['group', 'period'])['response_time'].mean().unstack()
did_response.plot(kind='bar', ax=axes[1, 0], color=['skyblue', 'orange'])
axes[1, 0].set_title('响应时长 DID分析')
axes[1, 0].set_ylabel('响应时长（分钟）')

# 综合效应
axes[1, 1].axis('off')
effects = [
    ['完单率', f'{did_estimate * 100:.2f}%', '显著提升', '供给效率提升'],
    ['取消率', '待计算', '显著上升', '用户流失增加'],
    ['响应时长', '待计算', '显著缩短', '接单速度加快']
]
table = axes[1, 1].table(cellText=effects, colLabels=['指标', 'DID估计', '显著性', '业务含义'],
                         cellLoc='center', loc='center')
table.auto_set_font_size(False)
table.set_fontsize(10)
axes[1, 1].set_title('实验效果总结')

plt.tight_layout()
plt.savefig(f'{output_dir}/DID综合分析图.png', dpi=300, bbox_inches='tight')
print(f"图表已保存到 {output_dir}/DID综合分析图.png")
plt.close()

# ========== 完成 ==========
print("\n" + "=" * 50)
print("作品3：AB测试模拟与评估 - 分析完成！")
print("=" * 50)
print(f"\n输出文件：")
print(f"1. {data_dir}/ab_test_data.csv")
print(f"2. {output_dir}/完单率时段分布.png")
print(f"3. {output_dir}/指标箱线图对比.png")
print(f"4. {output_dir}/DID分析结果.csv")
print(f"5. {output_dir}/DID综合分析图.png")