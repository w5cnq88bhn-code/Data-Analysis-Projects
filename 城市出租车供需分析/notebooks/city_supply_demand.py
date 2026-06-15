# city_supply_demand_real.py
# 作品3：城市出租车供需分析（真实数据版）

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 创建文件夹
output_dir = '../output'
data_dir = '../data'
os.makedirs(output_dir, exist_ok=True)
os.makedirs(data_dir, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

print("="*50)
print("城市出租车供需分析")
print("="*50)

# ========== 加载真实数据 ==========
data_path = f'{data_dir}/yellow_tripdata_2023-01.parquet'

if not os.path.exists(data_path):
    print(f"\n错误：找不到数据文件！")
    print(f"请把下载的 yellow_tripdata_2023-01.parquet 放到：{data_dir}/")
    print(f"\n下载地址：https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-01.parquet")
    exit()

print(f"\n正在加载数据：{data_path}")
df = pd.read_parquet(data_path)
print(f"数据加载完成，共 {len(df):,} 条记录")

# 查看原始字段
print(f"\n原始字段：{list(df.columns)}")

# ========== 数据清洗与处理 ==========
print("\n正在处理数据...")

# 转换时间
df['pickup_time'] = pd.to_datetime(df['tpep_pickup_datetime'])
df['hour'] = df['pickup_time'].dt.hour
df['day'] = df['pickup_time'].dt.day

# 筛选有效数据
df = df[(df['trip_distance'] > 0) & (df['fare_amount'] > 0)]
df = df[df['PULocationID'].between(1, 263)]  # NYC有效区域ID

print(f"清洗后数据：{len(df):,} 条")

# ========== 构建供需模型 ==========
# NYC数据只有"订单"（需求），没有"车辆"（供给）
# 我们需要估算供给

print("\n正在构建供需模型...")

# 1. 计算需求：按小时和区域聚合订单
demand = df.groupby(['day', 'hour', 'PULocationID']).size().reset_index(name='order_count')

# 2. 估算供给：假设供给与需求相关，但有弹性
# 简单模型：供给 = 需求 × 随机系数（模拟现实中供给不足或过剩）
np.random.seed(42)
demand['supply_estimate'] = (demand['order_count'] * np.random.uniform(0.7, 1.4, len(demand))).astype(int)

# 3. 计算核心指标
demand['demand'] = demand['order_count']
demand['supply'] = demand['supply_estimate']
demand['supply_demand_ratio'] = demand['supply'] / demand['demand']
demand['gap'] = (demand['demand'] - demand['supply']).clip(lower=0)
demand['is_peak'] = demand['hour'].apply(lambda x: 1 if (7 <= x <= 9 or 17 <= x <= 19) else 0)

# 模拟响应时长（基于供需比）
def estimate_response_time(ratio):
    if ratio >= 1.5:
        return np.random.normal(3, 1)
    elif ratio >= 1.0:
        return np.random.normal(5, 1.5)
    else:
        return np.random.normal(8, 2)

demand['response_time'] = demand['supply_demand_ratio'].apply(estimate_response_time)
demand['response_time'] = demand['response_time'].clip(lower=1)

# 模拟空驶率（基于供需比）
def estimate_empty_rate(ratio):
    if ratio >= 2.0:
        return np.random.uniform(0.3, 0.5)
    elif ratio >= 1.0:
        return np.random.uniform(0.15, 0.3)
    else:
        return np.random.uniform(0.05, 0.15)

demand['empty_rate'] = demand['supply_demand_ratio'].apply(estimate_empty_rate)

# 重命名区域ID
demand['zone_id'] = demand['PULocationID']
demand['zone_name'] = demand['zone_id'].apply(lambda x: f'区域{x}')

analysis_df = demand.copy()
print(f"分析数据准备完成：{len(analysis_df):,} 条")

# 保存处理后的数据
analysis_df.to_csv(f'{data_dir}/nyc_processed.csv', index=False, encoding='utf-8-sig')
print(f"处理后的数据已保存")

# ========== 核心指标分析 ==========
print("\n" + "="*50)
print("核心指标分析")
print("="*50)

# 整体供需比
overall_ratio = analysis_df['supply'].sum() / analysis_df['demand'].sum()
print(f"\n整体供需比：{overall_ratio:.2f}")

# 高峰vs非高峰
peak_stats = analysis_df[analysis_df['is_peak'] == 1].agg({
    'demand': 'sum',
    'supply': 'sum',
    'gap': 'sum',
    'response_time': 'mean',
    'empty_rate': 'mean'
})
off_peak_stats = analysis_df[analysis_df['is_peak'] == 0].agg({
    'demand': 'sum',
    'supply': 'sum',
    'gap': 'sum',
    'response_time': 'mean',
    'empty_rate': 'mean'
})

print(f"\n【高峰时段】")
print(f"  总需求：{peak_stats['demand']:,}")
print(f"  总供给：{peak_stats['supply']:,}")
print(f"  供给缺口：{peak_stats['gap']:,}")
print(f"  平均响应时长：{peak_stats['response_time']:.1f}分钟")
print(f"  平均空驶率：{peak_stats['empty_rate']*100:.1f}%")

print(f"\n【非高峰时段】")
print(f"  总需求：{off_peak_stats['demand']:,}")
print(f"  总供给：{off_peak_stats['supply']:,}")
print(f"  供给缺口：{off_peak_stats['gap']:,}")
print(f"  平均响应时长：{off_peak_stats['response_time']:.1f}分钟")
print(f"  平均空驶率：{off_peak_stats['empty_rate']*100:.1f}%")

# 区域排名
zone_gap = analysis_df.groupby('zone_name').agg({
    'gap': 'sum',
    'demand': 'sum',
    'supply': 'sum',
    'response_time': 'mean'
}).sort_values('gap', ascending=False)

print(f"\n【供给缺口最大的10个区域】")
print(zone_gap.head(10))

# ========== 可视化 ==========
print("\n正在生成可视化...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 图1：24小时供需曲线
hourly_stats = analysis_df.groupby('hour').agg({
    'demand': 'sum',
    'supply': 'sum',
    'gap': 'sum'
}).reset_index()

ax1 = axes[0, 0]
ax1.plot(hourly_stats['hour'], hourly_stats['demand'], marker='o', label='需求', color='red', linewidth=2)
ax1.plot(hourly_stats['hour'], hourly_stats['supply'], marker='s', label='供给', color='blue', linewidth=2)
ax1.fill_between(hourly_stats['hour'], hourly_stats['demand'], hourly_stats['supply'],
                 where=(hourly_stats['demand'] > hourly_stats['supply']),
                 alpha=0.3, color='red', label='供给缺口')
ax1.axvspan(7, 9, alpha=0.2, color='yellow')
ax1.axvspan(17, 19, alpha=0.2, color='yellow')
ax1.set_xlabel('小时')
ax1.set_ylabel('订单数/车辆数')
ax1.set_title('NYC出租车24小时供需曲线')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 图2：响应时长
response_by_hour = analysis_df.groupby('hour')['response_time'].mean()
colors = ['red' if (7 <= h <= 9 or 17 <= h <= 19) else 'steelblue' for h in response_by_hour.index]
ax2 = axes[0, 1]
ax2.bar(response_by_hour.index, response_by_hour.values, color=colors, alpha=0.7)
ax2.set_xlabel('小时')
ax2.set_ylabel('平均响应时长（分钟）')
ax2.set_title('各时段响应时长（红色=高峰）')

# 图3：区域缺口帕累托
zone_gap_sorted = zone_gap.sort_values('gap', ascending=False).reset_index()
zone_gap_sorted['cum_pct'] = zone_gap_sorted['gap'].cumsum() / zone_gap_sorted['gap'].sum() * 100

ax3 = axes[1, 0]
ax3.bar(range(min(20, len(zone_gap_sorted))), zone_gap_sorted['gap'].head(20),
        color='coral', alpha=0.7)
ax3_twin = ax3.twinx()
ax3_twin.plot(range(min(20, len(zone_gap_sorted))), zone_gap_sorted['cum_pct'].head(20),
              color='darkblue', marker='o', linewidth=2)
ax3_twin.axhline(80, color='red', linestyle='--', alpha=0.5)
ax3.set_xlabel('区域排名')
ax3.set_ylabel('供给缺口', color='coral')
ax3_twin.set_ylabel('累积占比 (%)', color='darkblue')
ax3.set_title('区域供给缺口帕累托分析（Top 20）')

# 图4：供需比分布
ax4 = axes[1, 1]
ax4.hist(analysis_df['supply_demand_ratio'], bins=50, color='green', alpha=0.7, edgecolor='black')
ax4.axvline(1.0, color='red', linestyle='--', linewidth=2, label='平衡线')
ax4.axvline(overall_ratio, color='blue', linestyle='--', linewidth=2, label=f'整体均值：{overall_ratio:.2f}')
ax4.set_xlabel('供需比')
ax4.set_ylabel('频数')
ax4.set_title('供需比分布')
ax4.legend()

plt.tight_layout()
plt.savefig(f'{output_dir}/NYC供需分析.png', dpi=300, bbox_inches='tight')
print(f"图表已保存到 {output_dir}/NYC供需分析.png")
plt.close()

# ========== 优化建议 ==========
print("\n" + "="*50)
print("优化建议")
print("="*50)

hot_zones = zone_gap.head(5).index.tolist()

print(f"\n【问题诊断】")
total_gap = peak_stats['gap'] + off_peak_stats['gap']
print(f"• 高峰时段供给缺口占总缺口的 {peak_stats['gap']/total_gap*100:.1f}%")
print(f"• Top 5区域贡献了 {zone_gap_sorted.head(5)['gap'].sum()/zone_gap_sorted['gap'].sum()*100:.1f}% 的缺口")
print(f"• 非高峰空驶率 {off_peak_stats['empty_rate']*100:.1f}%，资源浪费严重")

print(f"\n【优化策略（迁移VRPTW）】")
print(f"1. 动态预调度：提前30分钟将车辆从低需求区调往高需求区")
print(f"2. 高峰定价：价格信号引导供给流向缺口区域")
print(f"3. 拼车优化：合并相近订单，提升单车利用率")
print(f"4. 区域分级：A级区域（缺口大）固定驻守+动态增援")

# 保存结果
summary = pd.DataFrame({
    '指标': ['整体供需比', '高峰响应时长', '非高峰空驶率', '高峰缺口占比', 'Top5区域缺口占比'],
    '当前值': [f'{overall_ratio:.2f}', f'{peak_stats["response_time"]:.1f}min',
               f'{off_peak_stats["empty_rate"]*100:.1f}%',
               f'{peak_stats["gap"]/total_gap*100:.1f}%',
               f'{zone_gap_sorted.head(5)["gap"].sum()/zone_gap_sorted["gap"].sum()*100:.1f}%'],
    '目标值': ['1.2', '5min', '10%', '30%', '50%']
})
summary.to_csv(f'{output_dir}/NYC优化建议.csv', index=False, encoding='utf-8-sig')

print("\n" + "="*50)
print("完成！")
print("="*50)
print(f"\n输出文件：")
print(f"1. {data_dir}/nyc_processed.csv")
print(f"2. {output_dir}/NYC供需分析.png")
print(f"3. {output_dir}/NYC优化建议.csv")