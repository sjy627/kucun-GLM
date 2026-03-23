# -*- coding: utf-8 -*-
"""
库存数据自动化分析与预警脚本
功能：库存预警、滞销识别、周转率统计、可视化分析
"""

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime, timedelta
import warnings
import os
import sys

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def flush_print(*args, **kwargs):
    print(*args, **kwargs)
    sys.stdout.flush()


class InventoryAnalyzer:
    """库存数据分析器"""
    
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.alerts = []
        self.stats = {}
        
    def load_data(self):
        """读取库存数据"""
        flush_print(f"正在读取数据: {self.data_path}")
        
        if self.data_path.endswith('.csv'):
            self.df = pd.read_csv(self.data_path, encoding='utf-8-sig')
        elif self.data_path.endswith('.xlsx') or self.data_path.endswith('.xls'):
            self.df = pd.read_excel(self.data_path)
        else:
            raise ValueError("不支持的文件格式，请使用CSV或Excel文件")
        
        flush_print(f"成功加载 {len(self.df)} 条记录")
        return self.df
    
    def auto_detect_columns(self):
        """自动检测列名"""
        column_mapping = {}
        
        keywords = {
            'product_id': ['商品id', '产品id', '编号', 'sku', 'id', '货号'],
            'product_name': ['商品名称', '产品名称', '名称', '商品', '产品', 'name'],
            'stock': ['库存', '库存量', '当前库存', '现有库存', 'stock', '数量'],
            'sales_7d': ['近7天销量', '7天销量', '周销量', '近7日销量', 'sales_7d', '销量'],
            'sales_total': ['总销量', '累计销量', '历史销量', 'sales'],
            'cost': ['成本', '进价', '采购价', 'cost', '单价'],
            'price': ['售价', '销售价', '单价', 'price'],
            'category': ['分类', '类别', '品类', 'category', '类型'],
            'last_sale_date': ['最后销售日期', '最近销售日期', 'last_sale_date']
        }
        
        for col in self.df.columns:
            col_lower = col.lower().strip()
            for key, kws in keywords.items():
                for kw in kws:
                    if kw in col_lower:
                        column_mapping[key] = col
                        break
        
        self.column_mapping = column_mapping
        flush_print(f"自动检测到的列映射: {column_mapping}")
        return column_mapping
    
    def calculate_thresholds(self):
        """自动计算预警阈值"""
        if 'stock' not in self.column_mapping:
            raise ValueError("未检测到库存列")
        
        stock_col = self.column_mapping['stock']
        stocks = self.df[stock_col].dropna()
        
        stock_mean = stocks.mean()
        stock_std = stocks.std()
        stock_median = stocks.median()
        
        self.thresholds = {
            'low_stock': max(5, stock_median * 0.2),
            'overstock': stock_median * 3,
            'slow_moving_days': 30,
            'fast_turnover': 0.8,
            'slow_turnover': 0.2
        }
        
        if 'sales_7d' in self.column_mapping:
            sales_col = self.column_mapping['sales_7d']
            sales = self.df[sales_col].dropna()
            if len(sales) > 0 and sales.mean() > 0:
                self.thresholds['low_stock'] = max(5, sales.mean() * 2)
        
        flush_print(f"自动计算阈值: {self.thresholds}")
        return self.thresholds
    
    def analyze_low_stock(self):
        """分析库存过低商品"""
        stock_col = self.column_mapping.get('stock')
        if not stock_col:
            return pd.DataFrame()
        
        threshold = self.thresholds['low_stock']
        
        low_stock_df = self.df[self.df[stock_col] <= threshold].copy()
        
        if 'product_name' in self.column_mapping:
            name_col = self.column_mapping['product_name']
            low_stock_df['商品名称'] = low_stock_df[name_col]
        
        low_stock_df['当前库存'] = low_stock_df[stock_col]
        low_stock_df['预警等级'] = low_stock_df[stock_col].apply(
            lambda x: '紧急' if x <= threshold * 0.3 else ('警告' if x <= threshold * 0.6 else '注意')
        )
        
        self.alerts.append({
            'type': 'low_stock',
            'title': '库存过低预警',
            'data': low_stock_df,
            'count': len(low_stock_df)
        })
        
        return low_stock_df
    
    def analyze_overstock(self):
        """分析库存积压商品"""
        stock_col = self.column_mapping.get('stock')
        sales_col = self.column_mapping.get('sales_7d')
        
        if not stock_col:
            return pd.DataFrame()
        
        threshold = self.thresholds['overstock']
        
        overstock_df = self.df[self.df[stock_col] > threshold].copy()
        
        if sales_col and sales_col in overstock_df.columns:
            overstock_df = overstock_df[overstock_df[sales_col] < overstock_df[stock_col] * 0.1].copy()
        
        if 'product_name' in self.column_mapping:
            name_col = self.column_mapping['product_name']
            overstock_df['商品名称'] = overstock_df[name_col]
        
        overstock_df['当前库存'] = overstock_df[stock_col]
        
        if sales_col and sales_col in overstock_df.columns:
            overstock_df['近7天销量'] = overstock_df[sales_col]
            overstock_df['预计消化天数'] = overstock_df.apply(
                lambda row: row[stock_col] / max(row[sales_col], 1) * 7 if row[sales_col] > 0 else 999,
                axis=1
            )
        
        self.alerts.append({
            'type': 'overstock',
            'title': '库存积压预警',
            'data': overstock_df,
            'count': len(overstock_df)
        })
        
        return overstock_df
    
    def analyze_sales_trend(self):
        """分析近7天销量趋势"""
        sales_col = self.column_mapping.get('sales_7d')
        
        if not sales_col:
            return None
        
        sales = self.df[sales_col].dropna()
        
        self.stats['sales_trend'] = {
            'total_7d': sales.sum(),
            'avg_7d': sales.mean(),
            'max_7d': sales.max(),
            'min_7d': sales.min(),
            'median_7d': sales.median(),
            'std_7d': sales.std()
        }
        
        if 'category' in self.column_mapping:
            cat_col = self.column_mapping['category']
            category_sales = self.df.groupby(cat_col)[sales_col].sum().sort_values(ascending=False)
            self.stats['category_sales'] = category_sales
        
        return self.stats['sales_trend']
    
    def calculate_turnover_rate(self):
        """计算周转率"""
        stock_col = self.column_mapping.get('stock')
        sales_col = self.column_mapping.get('sales_7d')
        
        if not stock_col or not sales_col:
            return None
        
        df_temp = self.df.copy()
        df_temp['周转率'] = df_temp.apply(
            lambda row: row[sales_col] / max(row[stock_col], 1) if row[stock_col] > 0 else 0,
            axis=1
        )
        
        self.stats['turnover'] = {
            'avg_turnover': df_temp['周转率'].mean(),
            'median_turnover': df_temp['周转率'].median(),
            'high_turnover_count': len(df_temp[df_temp['周转率'] > self.thresholds['fast_turnover']]),
            'low_turnover_count': len(df_temp[df_temp['周转率'] < self.thresholds['slow_turnover']])
        }
        
        self.df['周转率'] = df_temp['周转率']
        
        return self.stats['turnover']
    
    def calculate_stockout_rate(self):
        """计算缺货率"""
        stock_col = self.column_mapping.get('stock')
        
        if not stock_col:
            return None
        
        total_products = len(self.df)
        out_of_stock = len(self.df[self.df[stock_col] == 0])
        low_stock = len(self.df[self.df[stock_col] <= self.thresholds['low_stock']])
        
        self.stats['stockout'] = {
            'total_products': total_products,
            'out_of_stock_count': out_of_stock,
            'low_stock_count': low_stock,
            'stockout_rate': out_of_stock / total_products * 100 if total_products > 0 else 0,
            'low_stock_rate': low_stock / total_products * 100 if total_products > 0 else 0
        }
        
        return self.stats['stockout']
    
    def generate_visualizations(self, output_dir='output'):
        """生成可视化图表"""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('库存数据分析报告', fontsize=16, fontweight='bold')
        
        self._plot_stock_distribution(axes[0, 0])
        self._plot_sales_trend(axes[0, 1])
        self._plot_alert_pie(axes[1, 0])
        self._plot_turnover_distribution(axes[1, 1])
        
        plt.tight_layout()
        
        report_path = os.path.join(output_dir, 'inventory_report.png')
        plt.savefig(report_path, dpi=150, bbox_inches='tight')
        flush_print(f"分析报告已保存: {report_path}")
        
        plt.close()
        
        return report_path
    
    def _plot_stock_distribution(self, ax):
        """绘制库存水平分布柱状图"""
        stock_col = self.column_mapping.get('stock')
        if not stock_col:
            ax.text(0.5, 0.5, '无库存数据', ha='center', va='center')
            return
        
        stocks = self.df[stock_col].dropna()
        
        low = self.thresholds['low_stock']
        over = self.thresholds['overstock']
        
        bins = [0, low, low * 2, min(low * 5, over), over, float('inf')]
        bins = sorted(set(bins))
        labels = ['缺货', '低库存', '正常偏低', '正常', '高库存', '积压'][:len(bins)-1]
        
        stock_levels = pd.cut(stocks, bins=bins, labels=labels, include_lowest=True)
        level_counts = stock_levels.value_counts().sort_index()
        
        colors = ['#ff4444', '#ff8844', '#ffcc44', '#44cc44', '#4488ff', '#8844ff']
        bars = ax.bar(range(len(level_counts)), level_counts.values, 
                     color=colors[:len(level_counts)])
        
        ax.set_xlabel('库存水平')
        ax.set_ylabel('商品数量')
        ax.set_title('库存水平分布')
        ax.set_xticks(range(len(level_counts)))
        ax.set_xticklabels(level_counts.index, rotation=45)
        
        for bar, count in zip(bars, level_counts.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                   str(count), ha='center', va='bottom')
    
    def _plot_sales_trend(self, ax):
        """绘制销量趋势折线图"""
        sales_col = self.column_mapping.get('sales_7d')
        if not sales_col:
            ax.text(0.5, 0.5, '无销量数据', ha='center', va='center')
            return
        
        sales = self.df[sales_col].dropna().sort_values(ascending=False).head(20)
        
        if 'product_name' in self.column_mapping:
            name_col = self.column_mapping['product_name']
            labels = self.df.loc[sales.index, name_col].values
            labels = [str(l)[:8] + '...' if len(str(l)) > 8 else str(l) for l in labels]
        else:
            labels = [f'商品{i+1}' for i in range(len(sales))]
        
        ax.plot(range(len(sales)), sales.values, marker='o', linewidth=2, markersize=6)
        ax.fill_between(range(len(sales)), sales.values, alpha=0.3)
        
        ax.set_xlabel('商品排名')
        ax.set_ylabel('近7天销量')
        ax.set_title('TOP 20 商品销量趋势')
        ax.set_xticks(range(len(sales)))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        
        ax.axhline(y=sales.mean(), color='r', linestyle='--', label=f'平均值: {sales.mean():.1f}')
        ax.legend()
    
    def _plot_alert_pie(self, ax):
        """绘制缺货/积压商品占比图"""
        stockout_info = self.stats.get('stockout', {})
        overstock_count = len([a for a in self.alerts if a['type'] == 'overstock'])
        
        if not stockout_info:
            ax.text(0.5, 0.5, '无统计数据', ha='center', va='center')
            return
        
        total = stockout_info.get('total_products', 1)
        out_of_stock = stockout_info.get('out_of_stock_count', 0)
        low_stock = stockout_info.get('low_stock_count', 0) - out_of_stock
        normal = total - out_of_stock - low_stock - overstock_count
        
        sizes = [max(0, out_of_stock), max(0, low_stock), max(0, overstock_count), max(0, normal)]
        labels = ['缺货', '低库存', '积压', '正常']
        colors = ['#ff4444', '#ff8844', '#4488ff', '#44cc44']
        explode = (0.05, 0.02, 0.02, 0)
        
        sizes = [s for s in sizes if s > 0]
        labels = labels[:len(sizes)]
        colors = colors[:len(sizes)]
        explode = explode[:len(sizes)]
        
        if sizes:
            wedges, texts, autotexts = ax.pie(sizes, explode=explode, labels=labels, 
                                              colors=colors, autopct='%1.1f%%',
                                              shadow=True, startangle=90)
            ax.set_title('库存状态分布')
        else:
            ax.text(0.5, 0.5, '无数据', ha='center', va='center')
    
    def _plot_turnover_distribution(self, ax):
        """绘制周转率分布图"""
        if '周转率' not in self.df.columns:
            ax.text(0.5, 0.5, '无周转率数据', ha='center', va='center')
            return
        
        turnover = self.df['周转率'].dropna()
        turnover = turnover[turnover <= turnover.quantile(0.95)]
        
        ax.hist(turnover, bins=20, color='#4488ff', edgecolor='white', alpha=0.7)
        
        ax.axvline(x=self.thresholds['slow_turnover'], color='red', 
                   linestyle='--', label=f'低周转线: {self.thresholds["slow_turnover"]}')
        ax.axvline(x=self.thresholds['fast_turnover'], color='green', 
                   linestyle='--', label=f'高周转线: {self.thresholds["fast_turnover"]}')
        
        ax.set_xlabel('周转率')
        ax.set_ylabel('商品数量')
        ax.set_title('周转率分布')
        ax.legend()
    
    def generate_alert_report(self, output_dir='output'):
        """生成库存预警清单"""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        report_lines = []
        report_lines.append("=" * 60)
        report_lines.append("库存预警清单报告")
        report_lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("=" * 60)
        
        report_lines.append("\n【统计概览】")
        if 'stockout' in self.stats:
            s = self.stats['stockout']
            report_lines.append(f"  总商品数: {s['total_products']}")
            report_lines.append(f"  缺货商品: {s['out_of_stock_count']} ({s['stockout_rate']:.1f}%)")
            report_lines.append(f"  低库存商品: {s['low_stock_count']} ({s['low_stock_rate']:.1f}%)")
        
        if 'turnover' in self.stats:
            t = self.stats['turnover']
            report_lines.append(f"  平均周转率: {t['avg_turnover']:.3f}")
            report_lines.append(f"  高周转商品: {t['high_turnover_count']}")
            report_lines.append(f"  低周转商品: {t['low_turnover_count']}")
        
        if 'sales_trend' in self.stats:
            st = self.stats['sales_trend']
            report_lines.append(f"  7天总销量: {st['total_7d']:.0f}")
            report_lines.append(f"  7天日均销量: {st['avg_7d']:.1f}")
        
        for alert in self.alerts:
            report_lines.append(f"\n{'=' * 60}")
            report_lines.append(f"【{alert['title']}】 共 {alert['count']} 件商品")
            report_lines.append("-" * 60)
            
            if alert['count'] > 0:
                display_cols = ['商品名称', '当前库存', '预警等级']
                if '近7天销量' in alert['data'].columns:
                    display_cols.append('近7天销量')
                if '预计消化天数' in alert['data'].columns:
                    display_cols.append('预计消化天数')
                
                available_cols = [c for c in display_cols if c in alert['data'].columns]
                
                if available_cols:
                    alert_data = alert['data'][available_cols].head(20)
                    report_lines.append(alert_data.to_string(index=False))
                    if alert['count'] > 20:
                        report_lines.append(f"\n... 还有 {alert['count'] - 20} 件商品未显示")
        
        report_lines.append(f"\n{'=' * 60}")
        report_lines.append("报告结束")
        
        report_content = '\n'.join(report_lines)
        
        report_path = os.path.join(output_dir, 'inventory_alert_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        flush_print(f"预警清单已保存: {report_path}")
        flush_print("\n" + report_content)
        
        return report_path
    
    def run_analysis(self):
        """运行完整分析流程"""
        flush_print("\n" + "=" * 50)
        flush_print("开始库存数据分析...")
        flush_print("=" * 50)
        
        self.load_data()
        self.auto_detect_columns()
        self.calculate_thresholds()
        
        flush_print("\n正在分析库存过低商品...")
        self.analyze_low_stock()
        
        flush_print("正在分析库存积压商品...")
        self.analyze_overstock()
        
        flush_print("正在分析销量趋势...")
        self.analyze_sales_trend()
        
        flush_print("正在计算周转率...")
        self.calculate_turnover_rate()
        
        flush_print("正在计算缺货率...")
        self.calculate_stockout_rate()
        
        flush_print("\n正在生成可视化报告...")
        self.generate_visualizations()
        
        flush_print("\n正在生成预警清单...")
        self.generate_alert_report()
        
        flush_print("\n" + "=" * 50)
        flush_print("分析完成!")
        flush_print("=" * 50)
        
        return self.stats, self.alerts


def create_sample_data(output_path='sample_inventory_data.csv'):
    """创建示例数据"""
    np.random.seed(42)
    
    n_products = 100
    
    categories = ['电子产品', '服装', '食品', '日用品', '办公用品']
    
    products = []
    for i in range(n_products):
        category = np.random.choice(categories)
        
        if category == '电子产品':
            base_sales = np.random.randint(5, 50)
            base_stock = np.random.randint(10, 200)
        elif category == '食品':
            base_sales = np.random.randint(20, 100)
            base_stock = np.random.randint(50, 500)
        elif category == '服装':
            base_sales = np.random.randint(10, 60)
            base_stock = np.random.randint(20, 300)
        else:
            base_sales = np.random.randint(5, 40)
            base_stock = np.random.randint(20, 200)
        
        if np.random.random() < 0.1:
            stock = np.random.randint(0, 5)
        elif np.random.random() < 0.15:
            stock = base_stock * np.random.randint(5, 10)
        else:
            stock = max(0, base_stock + np.random.randint(-50, 50))
        
        sales_7d = max(0, base_sales + np.random.randint(-10, 20))
        if stock == 0:
            sales_7d = 0
        
        products.append({
            '商品ID': f'SKU{i+1:04d}',
            '商品名称': f'{category}商品{i+1}',
            '分类': category,
            '当前库存': stock,
            '近7天销量': sales_7d,
            '成本价': round(np.random.uniform(10, 500), 2),
            '销售价': round(np.random.uniform(15, 800), 2)
        })
    
    df = pd.DataFrame(products)
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    flush_print(f"示例数据已创建: {output_path}")
    return output_path


if __name__ == '__main__':
    data_file = 'sample_inventory_data.csv'
    
    if not os.path.exists(data_file):
        flush_print("未找到数据文件，正在创建示例数据...")
        create_sample_data(data_file)
    
    analyzer = InventoryAnalyzer(data_file)
    stats, alerts = analyzer.run_analysis()
