# gacha_simulation.py
# 作品2：崩铁抽卡概率模拟与期望分析

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ========== 创建输出文件夹 ==========
output_dir = '../output'
data_dir = '../data'
os.makedirs(output_dir, exist_ok=True)
os.makedirs(data_dir, exist_ok=True)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 50)
print("作品2：崩铁抽卡概率模拟与期望分析")
print("=" * 50)

# ========== 抽卡机制参数 ==========
PITY_5STAR = 90  # 5星保底
PITY_4STAR = 10  # 4星保底
BASE_5STAR_RATE = 0.006  # 基础5星概率0.6%
BASE_4STAR_RATE = 0.051  # 基础4星概率5.1%

# 小保底机制（你修正后的概率）
# 50%直接UP + 50%常驻池8角色平分 = 56.25% UP
UP_RATE_SMALL_PITY = 0.5625  # 小保底出UP的概率
STANDARD_CHARACTERS = 8  # 常驻池8角色

# 大保底：必出UP
UP_RATE_BIG_PITY = 1.0

# 模拟次数
N_SIMULATIONS = 100000

print(f"\n抽卡机制参数：")
print(f"• 5星保底：{PITY_5STAR}抽")
print(f"• 小保底UP概率：{UP_RATE_SMALL_PITY * 100}%")
print(f"• 常驻池角色数：{STANDARD_CHARACTERS}")
print(f"• 模拟次数：{N_SIMULATIONS:,}次")


# ========== 抽卡模拟函数 ==========
def simulate_pull():
    """
    模拟一次完整的抽卡过程，直到抽出UP角色
    返回：抽数、是否歪了、是否触发大保底
    """
    pulls = 0
    five_star_count = 0
    last_was_up = False

    while True:
        pulls += 1

        # 计算当前5星概率（软保底机制）
        if pulls <= 73:
            rate_5star = BASE_5STAR_RATE
        elif pulls <= 89:
            # 74-89抽，概率线性提升
            rate_5star = BASE_5STAR_RATE + (pulls - 73) * 0.06
        else:
            # 90抽必出
            rate_5star = 1.0

        # 抽卡
        roll = np.random.random()

        if roll < rate_5star:
            # 出5星了！
            five_star_count += 1

            # 判断是不是UP
            if five_star_count == 1:
                # 第一个5星：小保底
                if np.random.random() < UP_RATE_SMALL_PITY:
                    # 出UP了！
                    return {
                        'pulls_to_up': pulls,
                        'pity_type': '小保底',
                        'was_warped': False,
                        'total_5stars': 1
                    }
                else:
                    # 歪了，继续抽大保底
                    last_was_up = False
            else:
                # 第二个5星：大保底，必出UP
                return {
                    'pulls_to_up': pulls,
                    'pity_type': '大保底',
                    'was_warped': True,
                    'total_5stars': 2
                }

        # 如果超过90抽还没出（理论上不可能），强制出
        if pulls >= 90 and five_star_count == 0:
            return {
                'pulls_to_up': pulls,
                'pity_type': '硬保底',
                'was_warped': False,
                'total_5stars': 1
            }


# ========== 运行模拟 ==========
print(f"\n正在运行模拟（{N_SIMULATIONS:,}次）...")

results = []
for i in range(N_SIMULATIONS):
    if (i + 1) % 10000 == 0:
        print(f"  进度：{(i + 1) / N_SIMULATIONS * 100:.0f}%")
    results.append(simulate_pull())

# 转换为DataFrame
df = pd.DataFrame(results)
print(f"\n模拟完成！共生成 {len(df)} 条记录")

# 保存数据
df.to_csv(f'{data_dir}/gacha_simulation.csv', index=False, encoding='utf-8-sig')
print(f"数据已保存到 {data_dir}/gacha_simulation.csv")

# ========== 统计分析 ==========
print("\n" + "=" * 50)
print("统计分析结果")
print("=" * 50)

# 期望抽数
mean_pulls = df['pulls_to_up'].mean()
median_pulls = df['pulls_to_up'].median()
print(f"\n【期望抽数】")
print(f"• 平均抽数：{mean_pulls:.2f}抽")
print(f"• 中位数：{median_pulls:.0f}抽")

# 保底类型分布
pity_stats = df['pity_type'].value_counts(normalize=True) * 100
print(f"\n【保底类型分布】")
for pity_type, pct in pity_stats.items():
    print(f"• {pity_type}：{pct:.2f}%")

# 歪率
warp_rate = df['was_warped'].mean() * 100
print(f"\n【歪率】")
print(f"• 需要大保底的比例：{warp_rate:.2f}%")

# 分位数
percentiles = [25, 50, 75, 90, 95, 99]
print(f"\n【分位数】")
for p in percentiles:
    val = np.percentile(df['pulls_to_up'], p)
    print(f"• {p}%玩家：{val:.0f}抽内出货")

# ========== 可视化 ==========
print("\n正在生成可视化图表...")

# 图1：抽数分布直方图
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 直方图
axes[0, 0].hist(df['pulls_to_up'], bins=50, color='skyblue', edgecolor='black', alpha=0.7)
axes[0, 0].axvline(mean_pulls, color='red', linestyle='--', linewidth=2, label=f'平均：{mean_pulls:.1f}抽')
axes[0, 0].axvline(median_pulls, color='orange', linestyle='--', linewidth=2, label=f'中位数：{median_pulls:.0f}抽')
axes[0, 0].set_xlabel('抽数')
axes[0, 0].set_ylabel('频数')
axes[0, 0].set_title('抽出UP角色的抽数分布')
axes[0, 0].legend()

# 累积分布图
sorted_pulls = np.sort(df['pulls_to_up'])
cumulative = np.arange(1, len(sorted_pulls) + 1) / len(sorted_pulls) * 100
axes[0, 1].plot(sorted_pulls, cumulative, color='green', linewidth=2)
axes[0, 1].axhline(50, color='red', linestyle='--', alpha=0.5, label='50%')
axes[0, 1].axhline(90, color='orange', linestyle='--', alpha=0.5, label='90%')
axes[0, 1].set_xlabel('抽数')
axes[0, 1].set_ylabel('累积概率 (%)')
axes[0, 1].set_title('累积分布：X抽内出货的概率')
axes[0, 1].legend()

# 保底类型饼图
pity_counts = df['pity_type'].value_counts()
axes[1, 0].pie(pity_counts.values, labels=pity_counts.index, autopct='%1.1f%%', startangle=90)
axes[1, 0].set_title('保底类型分布')

# 成本分析（假设160星琼/抽，648元=8080星琼）
cost_per_pull = 648 / 8080 * 160  # 约12.83元/抽
df['cost'] = df['pulls_to_up'] * cost_per_pull

axes[1, 1].hist(df['cost'], bins=50, color='gold', edgecolor='black', alpha=0.7)
axes[1, 1].axvline(df['cost'].mean(), color='red', linestyle='--', linewidth=2, label=f'平均：{df["cost"].mean():.0f}元')
axes[1, 1].set_xlabel('成本（元）')
axes[1, 1].set_ylabel('频数')
axes[1, 1].set_title('抽出UP角色的期望成本')
axes[1, 1].legend()

plt.tight_layout()
plt.savefig(f'{output_dir}/抽卡概率分析.png', dpi=300, bbox_inches='tight')
print(f"图表已保存到 {output_dir}/抽卡概率分析.png")
plt.close()

# ========== 对比分析：不同小保底概率的影响 ==========
print("\n" + "=" * 50)
print("对比分析：小保底概率对期望的影响")
print("=" * 50)

up_rates = [0.50, 0.5625, 0.60, 0.75, 1.0]
comparison_results = []

for up_rate in up_rates:
    # 快速模拟（用解析法而不是模拟，更快）
    # 简化模型：假设小保底概率为up_rate，大保底必出

    # 期望5星抽数（简化，实际更复杂）
    # 这里用已有的模拟数据做近似
    if up_rate == UP_RATE_SMALL_PITY:
        expected = mean_pulls
    else:
        # 理论估算
        # 小保底出UP概率 = up_rate
        # 需要大保底的概率 = 1 - up_rate
        # 期望5星数 = 1 + (1 - up_rate) * 1 = 2 - up_rate
        # 简化假设每次5星平均约50抽（实际有分布）
        expected = 50 * (2 - up_rate)  # 简化估算

    comparison_results.append({
        '小保底UP概率': f'{up_rate * 100}%',
        '期望抽数（估算）': f'{expected:.1f}',
        '相比50%的变化': f'{(expected - 50 * (2 - 0.5)):.1f}'
    })

comparison_df = pd.DataFrame(comparison_results)
print("\n" + comparison_df.to_string(index=False))

# 保存对比结果
comparison_df.to_csv(f'{output_dir}/小保底概率对比.csv', index=False, encoding='utf-8-sig')

# ========== 完成 ==========
print("\n" + "=" * 50)
print("抽卡概率模拟 - 分析完成！")
print("=" * 50)
print(f"\n核心结论：")
print(f"• 在56.25%小保底概率下，平均需要 {mean_pulls:.1f} 抽获得一个UP角色")
print(f"• 约 {warp_rate:.1f}% 的玩家会歪，需要触发大保底")
print(f"• 期望成本约 {df['cost'].mean():.0f} 元")

print(f"\n输出文件：")
print(f"1. {data_dir}/gacha_simulation.csv")
print(f"2. {output_dir}/抽卡概率分析.png")
print(f"3. {output_dir}/小保底概率对比.csv")