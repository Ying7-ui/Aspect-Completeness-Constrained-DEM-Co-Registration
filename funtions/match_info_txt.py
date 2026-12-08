import re
# 定义一个函数，用于查找并提取指定标签的数值
def extract_statistic_value(text, label):
    """使用正则表达式从文本中提取指定标签后的数值。"""
    
    # 模式解释:
    # 1. label         : 匹配统计量标签 (如 NMAD, Median)
    # 2. \s+:\s* : 匹配 1个或多个空格, 冒号, 0个或多个空格
    # 3. ([\d\.\-]+)  : 捕获数值（允许数字、小数点和负号）
    # 4. \s* : 匹配数值后的空格
    pattern = rf'{label}\s+:\s*([\d\.\-]+)\s*'
    
    # 使用 re.MULTILINE 确保跨行工作，re.IGNORECASE 忽略大小写
    match = re.search(pattern, text, re.MULTILINE | re.IGNORECASE)
    
    if match:
        # group(1) 包含捕获的数值字符串
        value_str = match.group(1).strip()
        try:
            return float(value_str)
        except ValueError:
            print(f"警告：无法将 '{value_str}' 转换为浮点数。")
            return None
    return None