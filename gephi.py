import pandas as pd
import jieba
import re
import os
from collections import Counter
from itertools import combinations

# =========================
# 1. 文件路径设置
# =========================
input_file = r"C:/Users/MLTZ/Desktop/bilibili_comments_full (1).csv"
stopwords_file = r"C:\Users\MLTZ\Desktop\stopwords.txt"
user_dict_file = r"C:\Users\MLTZ\Desktop\user_dict.txt"

output_clean_file = r"C:\Users\MLTZ\Desktop\clean_comments_utf8.csv"
output_wordfreq_file = r"C:\Users\MLTZ\Desktop\word_frequency.csv"
output_nodes_file = r"C:\Users\MLTZ\Desktop\nodes.csv"
output_edges_file = r"C:\Users\MLTZ\Desktop\edges.csv"

# =========================
# 2. 参数设置（论文版可调）
# =========================
WINDOW_SIZE = 3          # 滑动窗口大小，建议 2~4
MIN_WORD_FREQ = 3        # 最低词频阈值
MIN_EDGE_WEIGHT = 2      # 最低边权阈值
MIN_WORD_LENGTH = 2      # 最短词长，中文建议先设2
REMOVE_DUP_IN_DOC = False  # 是否在单条评论内部去重，短评论建议 False

# =========================
# 3. 读取 CSV（自动识别常见编码）
# =========================
encodings_to_try = ["utf-8", "utf-8-sig", "gbk", "gb18030"]
df = None
used_encoding = None

for enc in encodings_to_try:
    try:
        df = pd.read_csv(input_file, encoding=enc)
        used_encoding = enc
        print(f"[成功] 文件读取成功，编码为: {enc}")
        break
    except Exception as e:
        print(f"[失败] 尝试编码 {enc} 失败: {e}")

if df is None:
    raise ValueError("所有编码都读取失败，请检查文件路径、文件格式或文件是否损坏。")

# 统一另存为 UTF-8
df.to_csv(output_clean_file, index=False, encoding="utf-8-sig")
print(f"[成功] 已另存为 UTF-8 文件: {output_clean_file}")

# =========================
# 4. 自动识别评论列
# =========================
print("[信息] 当前列名：", df.columns.tolist())

possible_text_cols = ["text", "message", "comment", "content"]
text_col = None

for col in possible_text_cols:
    if col in df.columns:
        text_col = col
        break

if text_col is None:
    raise ValueError("没有找到评论文本列，请确认列名是否为 text / message / comment / content")

print(f"[成功] 使用评论列：{text_col}")

# =========================
# 5. 加载停用词
# =========================
stopwords = set()
if os.path.exists(stopwords_file):
    with open(stopwords_file, "r", encoding="utf-8") as f:
        for line in f:
            w = line.strip()
            if w:
                stopwords.add(w)
    print(f"[成功] 已加载停用词 {len(stopwords)} 个")
else:
    print("[警告] 未找到 stopwords.txt，将不使用停用词")

# =========================
# 6. 加载用户词典 / 自定义领域词
# =========================
if os.path.exists(user_dict_file):
    jieba.load_userdict(user_dict_file)
    print(f"[成功] 已加载用户词典: {user_dict_file}")
else:
    print("[提示] 未找到 user_dict.txt，继续使用默认词典")

# 额外手动补充几个高频研究词，防止误切分
domain_words = [
    
]
for w in domain_words:
    jieba.add_word(w)

# =========================
# 7. 文本清洗函数
# =========================
def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text)

    # 去网址
    text = re.sub(r"http\S+|www\S+", "", text)

    # 去@用户
    text = re.sub(r"@\S+", "", text)

    # 去话题标签 #xxx
    text = re.sub(r"#\S+", "", text)

    # 去多余符号，保留中文、英文、数字
    text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9\s]", " ", text)

    # 合并空格
    text = re.sub(r"\s+", " ", text).strip()

    return text

# =========================
# 8. 分词函数
# =========================
def tokenize(text):
    text = clean_text(text)
    words = jieba.lcut(text)

    result = []
    for w in words:
        w = w.strip()
        if not w:
            continue
        if w in stopwords:
            continue
        if w.isdigit():
            continue
        if len(w) < MIN_WORD_LENGTH:
            continue
        result.append(w)

    return result

# =========================
# 9. 提取评论文本并分词
# =========================
texts = df[text_col].dropna().astype(str).tolist()
print(f"[信息] 评论总数：{len(texts)}")

tokenized_texts = []
all_words = []

for text in texts:
    words = tokenize(text)
    if words:
        if REMOVE_DUP_IN_DOC:
            words = list(dict.fromkeys(words))
        tokenized_texts.append(words)
        all_words.extend(words)

print(f"[信息] 有效评论数：{len(tokenized_texts)}")
print(f"[信息] 总词数：{len(all_words)}")

# =========================
# 10. 词频统计
# =========================
word_freq = Counter(all_words)

freq_df = pd.DataFrame(
    word_freq.items(),
    columns=["word", "frequency"]
).sort_values(by="frequency", ascending=False)

freq_df.to_csv(output_wordfreq_file, index=False, encoding="utf-8-sig")
print(f"[成功] 词频表已保存：{output_wordfreq_file}")

# 保留达到阈值的词
selected_words = {w for w, f in word_freq.items() if f >= MIN_WORD_FREQ}
print(f"[信息] 词频 >= {MIN_WORD_FREQ} 的词数：{len(selected_words)}")

# =========================
# 11. 滑动窗口共现网络
# =========================
edge_counter = Counter()

for words in tokenized_texts:
    # 只保留高频词
    filtered_words = [w for w in words if w in selected_words]

    if len(filtered_words) < 2:
        continue

    # 滑动窗口共现
    for i in range(len(filtered_words)):
        window_words = filtered_words[i:i + WINDOW_SIZE]

        if len(window_words) < 2:
            continue

        # 窗口内部做两两组合
        for w1, w2 in combinations(window_words, 2):
            if w1 == w2:
                continue
            source, target = sorted([w1, w2])
            edge_counter[(source, target)] += 1

print(f"[信息] 原始边数量：{len(edge_counter)}")

# =========================
# 12. 边筛选
# =========================
edge_rows = []
for (source, target), weight in edge_counter.items():
    if weight >= MIN_EDGE_WEIGHT:
        edge_rows.append([source, target, weight])

edges_df = pd.DataFrame(edge_rows, columns=["source", "target", "weight"])

if edges_df.empty:
    raise ValueError(
        "没有生成有效边。建议调低参数，例如：MIN_WORD_FREQ=2，MIN_EDGE_WEIGHT=1，WINDOW_SIZE=4"
    )

print(f"[成功] 筛选后边数：{len(edges_df)}")

# =========================
# 13. 生成节点表
# =========================
node_words = set(edges_df["source"]).union(set(edges_df["target"]))

# 计算每个节点的加权度（简单版：把关联边权相加）
weighted_degree = Counter()
for _, row in edges_df.iterrows():
    s = row["source"]
    t = row["target"]
    w = row["weight"]
    weighted_degree[s] += w
    weighted_degree[t] += w

nodes_data = []
for w in node_words:
    nodes_data.append([
        w,                    # id
        w,                    # label
        word_freq[w],         # frequency
        weighted_degree[w]    # weighted_degree
    ])

nodes_df = pd.DataFrame(
    nodes_data,
    columns=["id", "label", "frequency", "weighted_degree"]
).sort_values(by="weighted_degree", ascending=False)

print(f"[成功] 节点数：{len(nodes_df)}")

# =========================
# 14. 保存节点表和边表
# =========================
nodes_df.to_csv(output_nodes_file, index=False, encoding="utf-8-sig")
edges_df.to_csv(output_edges_file, index=False, encoding="utf-8-sig")

print(f"[成功] 节点表已保存：{output_nodes_file}")
print(f"[成功] 边表已保存：{output_edges_file}")

# =========================
# 15. 输出前20个高频词和前20条强边，便于检查
# =========================
print("\n========== 前20个高频词 ==========")
print(freq_df.head(20).to_string(index=False))

print("\n========== 前20条强边 ==========")
print(edges_df.sort_values(by="weight", ascending=False).head(20).to_string(index=False))

print("\n[全部完成] 现在你可以把 nodes.csv 和 edges.csv 导入 Gephi。")