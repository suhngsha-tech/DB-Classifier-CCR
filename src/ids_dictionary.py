"""
Chinese Character Structural Taxonomy (tau) and Multi-Level Recursive IDS Dictionary.

Structure types follow Section III.C of the manuscript:
    tau = {Independent, Left-Right, Top-Bottom, Enclosure, Triangular, Special}

Each compound entry maps a character to (structure_type, [child_components...]),
enabling deterministic multi-level recursive decomposition down to indivisible
independent components (monograms) or any configured maximum depth d_max.
"""

from typing import Dict, List, Tuple, Set

STRUCTURE_TYPES = (
    "Independent",
    "Left-Right",
    "Top-Bottom",
    "Enclosure",
    "Triangular",
    "Special",
)

# Recursive Ideographic Description Structure (IDS) map:
# char -> (structure_type, [sub_components in canonical writing order])
# Characters absent from this map are treated as indivisible "Independent" monograms.
IDS_MAP: Dict[str, Tuple[str, List[str]]] = {
    # --- Left-Right structures (including visually similar pairs from Fig. 2a & classic confusables) ---
    "体": ("Left-Right", ["亻", "本"]),
    "休": ("Left-Right", ["亻", "木"]),
    "椅": ("Left-Right", ["木", "奇"]),
    "倚": ("Left-Right", ["亻", "奇"]),
    "晴": ("Left-Right", ["日", "青"]),
    "睛": ("Left-Right", ["目", "青"]),
    "请": ("Left-Right", ["讠", "青"]),
    "清": ("Left-Right", ["氵", "青"]),
    "情": ("Left-Right", ["忄", "青"]),
    "精": ("Left-Right", ["米", "青"]),
    "辨": ("Left-Right", ["辛", "讠", "辛"]),
    "辩": ("Left-Right", ["辛", "讠", "辛"]),
    "瓣": ("Left-Right", ["辛", "瓜", "辛"]),
    "辫": ("Left-Right", ["辛", "纟", "辛"]),
    "拔": ("Left-Right", ["扌", "犮"]),
    "拨": ("Left-Right", ["扌", "发"]),
    "折": ("Left-Right", ["扌", "斤"]),
    "拆": ("Left-Right", ["扌", "斥"]),
    "析": ("Left-Right", ["木", "斤"]),
    "诉": ("Left-Right", ["讠", "斥"]),
    "治": ("Left-Right", ["氵", "台"]),
    "冶": ("Left-Right", ["冫", "台"]),
    "决": ("Left-Right", ["冫", "夬"]),
    "诀": ("Left-Right", ["讠", "夬"]),
    "快": ("Left-Right", ["忄", "夬"]),
    "块": ("Left-Right", ["土", "夬"]),
    "江": ("Left-Right", ["氵", "工"]),
    "红": ("Left-Right", ["纟", "工"]),
    "功": ("Left-Right", ["工", "力"]),
    "明": ("Left-Right", ["日", "月"]),
    "朋": ("Left-Right", ["月", "月"]),
    "林": ("Left-Right", ["木", "木"]),
    "材": ("Left-Right", ["木", "才"]),
    "村": ("Left-Right", ["木", "寸"]),
    "时": ("Left-Right", ["日", "寸"]),
    "对": ("Left-Right", ["又", "寸"]),
    "住": ("Left-Right", ["亻", "主"]),
    "注": ("Left-Right", ["氵", "主"]),
    "柱": ("Left-Right", ["木", "主"]),
    "驻": ("Left-Right", ["马", "主"]),
    "往": ("Left-Right", ["彳", "主"]),
    "微": ("Left-Right", ["彳", "山", "一", "几", "攵"]),
    "徽": ("Left-Right", ["彳", "山", "一", "糸", "攵"]),
    "次": ("Left-Right", ["冫", "欠"]),
    "吹": ("Left-Right", ["口", "欠"]),
    "饮": ("Left-Right", ["饣", "欠"]),
    "软": ("Left-Right", ["车", "欠"]),
    "汉": ("Left-Right", ["氵", "又"]),
    "叹": ("Left-Right", ["口", "又"]),
    "仅": ("Left-Right", ["亻", "又"]),
    "权": ("Left-Right", ["木", "又"]),
    "双": ("Left-Right", ["又", "又"]),
    "部": ("Left-Right", ["咅", "阝"]),
    "陪": ("Left-Right", ["阝", "咅"]),
    "倍": ("Left-Right", ["亻", "咅"]),
    "培": ("Left-Right", ["土", "咅"]),
    "赔": ("Left-Right", ["贝", "咅"]),
    "湖": ("Left-Right", ["氵", "胡"]),
    "胡": ("Left-Right", ["古", "月"]),
    "糊": ("Left-Right", ["米", "胡"]),
    "蝴": ("Left-Right", ["虫", "胡"]),
    "谢": ("Left-Right", ["讠", "射"]),
    "射": ("Left-Right", ["身", "寸"]),
    "树": ("Left-Right", ["木", "对"]),
    "做": ("Left-Right", ["亻", "故"]),
    "故": ("Left-Right", ["古", "攵"]),
    "作": ("Left-Right", ["亻", "乍"]),
    "昨": ("Left-Right", ["日", "乍"]),
    "炸": ("Left-Right", ["火", "乍"]),
    "诈": ("Left-Right", ["讠", "乍"]),
    "机": ("Left-Right", ["木", "几"]),
    "肌": ("Left-Right", ["月", "几"]),
    "饥": ("Left-Right", ["饣", "几"]),
    "识": ("Left-Right", ["讠", "只"]),
    "织": ("Left-Right", ["纟", "只"]),
    "积": ("Left-Right", ["禾", "只"]),
    "和": ("Left-Right", ["禾", "口"]),
    "知": ("Left-Right", ["矢", "口"]),
    "加": ("Left-Right", ["力", "口"]),
    "如": ("Left-Right", ["女", "口"]),
    "好": ("Left-Right", ["女", "子"]),
    "妈": ("Left-Right", ["女", "马"]),
    "吗": ("Left-Right", ["口", "马"]),
    "码": ("Left-Right", ["石", "马"]),
    "蚂": ("Left-Right", ["虫", "马"]),
    "比": ("Left-Right", ["匕", "匕"]),
    "北": ("Left-Right", ["爿", "匕"]),
    "此": ("Left-Right", ["止", "匕"]),
    "化": ("Left-Right", ["亻", "匕"]),
    "他": ("Left-Right", ["亻", "也"]),
    "她": ("Left-Right", ["女", "也"]),
    "地": ("Left-Right", ["土", "也"]),
    "池": ("Left-Right", ["氵", "也"]),
    "驰": ("Left-Right", ["马", "也"]),
    "施": ("Left-Right", ["方", "也"]),
    "放": ("Left-Right", ["方", "攵"]),
    "防": ("Left-Right", ["阝", "方"]),
    "访": ("Left-Right", ["讠", "方"]),
    "仿": ("Left-Right", ["亻", "方"]),
    "纺": ("Left-Right", ["纟", "方"]),

    # --- Top-Bottom structures ---
    "旱": ("Top-Bottom", ["日", "干"]),
    "早": ("Top-Bottom", ["日", "十"]),
    "菜": ("Top-Bottom", ["艹", "采"]),
    "莱": ("Top-Bottom", ["艹", "来"]),
    "采": ("Top-Bottom", ["爫", "木"]),
    "奇": ("Top-Bottom", ["大", "可"]),
    "杏": ("Top-Bottom", ["木", "口"]),
    "呆": ("Top-Bottom", ["口", "木"]),
    "古": ("Top-Bottom", ["十", "口"]),
    "吉": ("Top-Bottom", ["士", "口"]),
    "台": ("Top-Bottom", ["厶", "口"]),
    "只": ("Top-Bottom", ["口", "八"]),
    "兄": ("Top-Bottom", ["口", "儿"]),
    "克": ("Top-Bottom", ["古", "儿"]),
    "兑": ("Top-Bottom", ["丷", "兄"]),
    "音": ("Top-Bottom", ["立", "日"]),
    "意": ("Top-Bottom", ["音", "心"]),
    "息": ("Top-Bottom", ["自", "心"]),
    "思": ("Top-Bottom", ["田", "心"]),
    "恩": ("Top-Bottom", ["因", "心"]),
    "志": ("Top-Bottom", ["士", "心"]),
    "忠": ("Top-Bottom", ["中", "心"]),
    "念": ("Top-Bottom", ["今", "心"]),
    "忘": ("Top-Bottom", ["亡", "心"]),
    "忙": ("Left-Right", ["忄", "亡"]),
    "盲": ("Top-Bottom", ["亡", "目"]),
    "青": ("Top-Bottom", ["龶", "月"]),
    "责": ("Top-Bottom", ["龶", "贝"]),
    "素": ("Top-Bottom", ["龶", "糸"]),
    "毒": ("Top-Bottom", ["龶", "母"]),
    "买": ("Top-Bottom", ["乛", "头"]),
    "卖": ("Top-Bottom", ["十", "买"]),
    "花": ("Top-Bottom", ["艹", "化"]),
    "草": ("Top-Bottom", ["艹", "早"]),
    "苗": ("Top-Bottom", ["艹", "田"]),
    "茶": ("Top-Bottom", ["艹", "人", "木"]),
    "若": ("Top-Bottom", ["艹", "右"]),
    "苦": ("Top-Bottom", ["艹", "古"]),
    "芳": ("Top-Bottom", ["艹", "方"]),
    "房": ("Enclosure", ["户", "方"]),
    "壹": ("Top-Bottom", ["士", "冖", "豆"]),
    "恣": ("Top-Bottom", ["次", "心"]),
    "懿": ("Left-Right", ["壹", "恣"]),
    "咅": ("Top-Bottom", ["立", "口"]),
    "主": ("Top-Bottom", ["丶", "王"]),
    "玉": ("Special", ["王", "丶"]),
    "字": ("Top-Bottom", ["宀", "子"]),
    "安": ("Top-Bottom", ["宀", "女"]),
    "家": ("Top-Bottom", ["宀", "豕"]),
    "定": ("Top-Bottom", ["宀", "疋"]),
    "宝": ("Top-Bottom", ["宀", "玉"]),
    "实": ("Top-Bottom", ["宀", "头"]),
    "容": ("Top-Bottom", ["宀", "谷"]),
    "客": ("Top-Bottom", ["宀", "各"]),
    "各": ("Top-Bottom", ["夂", "口"]),
    "名": ("Top-Bottom", ["夕", "口"]),
    "多": ("Top-Bottom", ["夕", "夕"]),
    "炎": ("Top-Bottom", ["火", "火"]),
    "吕": ("Top-Bottom", ["口", "口"]),
    "昌": ("Top-Bottom", ["日", "日"]),
    "男": ("Top-Bottom", ["田", "力"]),
    "架": ("Top-Bottom", ["加", "木"]),
    "驾": ("Top-Bottom", ["加", "马"]),
    "贺": ("Top-Bottom", ["加", "贝"]),
    "香": ("Top-Bottom", ["禾", "日"]),
    "季": ("Top-Bottom", ["禾", "子"]),
    "秀": ("Top-Bottom", ["禾", "乃"]),
    "李": ("Top-Bottom", ["木", "子"]),
    "杰": ("Top-Bottom", ["木", "灬"]),
    "热": ("Top-Bottom", ["执", "灬"]),
    "照": ("Top-Bottom", ["昭", "灬"]),
    "昭": ("Left-Right", ["日", "召"]),
    "召": ("Top-Bottom", ["刀", "口"]),
    "照": ("Top-Bottom", ["昭", "灬"]),

    # --- Enclosure structures ---
    "问": ("Enclosure", ["门", "口"]),
    "间": ("Enclosure", ["门", "日"]),
    "闷": ("Enclosure", ["门", "心"]),
    "闻": ("Enclosure", ["门", "耳"]),
    "闪": ("Enclosure", ["门", "人"]),
    "闭": ("Enclosure", ["门", "才"]),
    "闲": ("Enclosure", ["门", "木"]),
    "闹": ("Enclosure", ["门", "市"]),
    "国": ("Enclosure", ["囗", "玉"]),
    "团": ("Enclosure", ["囗", "才"]),
    "因": ("Enclosure", ["囗", "大"]),
    "困": ("Enclosure", ["囗", "木"]),
    "回": ("Enclosure", ["囗", "口"]),
    "园": ("Enclosure", ["囗", "元"]),
    "圆": ("Enclosure", ["囗", "员"]),
    "员": ("Top-Bottom", ["口", "贝"]),
    "固": ("Enclosure", ["囗", "古"]),
    "围": ("Enclosure", ["囗", "韦"]),
    "图": ("Enclosure", ["囗", "冬"]),
    "冬": ("Top-Bottom", ["夂", "冫"]),
    "可": ("Enclosure", ["丁", "口"]),
    "司": ("Enclosure", ["刁", "一", "口"]),
    "同": ("Enclosure", ["冂", "一", "口"]),
    "周": ("Enclosure", ["冂", "吉"]),
    "风": ("Enclosure", ["几", "乂"]),
    "凤": ("Enclosure", ["几", "又"]),
    "区": ("Enclosure", ["匚", "乂"]),
    "医": ("Enclosure", ["匚", "矢"]),
    "匹": ("Enclosure", ["匚", "儿"]),
    "匠": ("Enclosure", ["匚", "斤"]),
    "病": ("Enclosure", ["疒", "丙"]),
    "痛": ("Enclosure", ["疒", "甬"]),
    "疾": ("Enclosure", ["疒", "矢"]),
    "疲": ("Enclosure", ["疒", "皮"]),
    "远": ("Enclosure", ["辶", "元"]),
    "近": ("Enclosure", ["辶", "斤"]),
    "进": ("Enclosure", ["辶", "井"]),
    "迎": ("Enclosure", ["辶", "卬"]),
    "送": ("Enclosure", ["辶", "关"]),
    "过": ("Enclosure", ["辶", "寸"]),
    "这": ("Enclosure", ["辶", "文"]),
    "道": ("Enclosure", ["辶", "首"]),
    "通": ("Enclosure", ["辶", "甬"]),
    "建": ("Enclosure", ["廴", "聿"]),
    "延": ("Enclosure", ["廴", "正"]),

    # --- Triangular structures ---
    "晶": ("Triangular", ["日", "日", "日"]),
    "品": ("Triangular", ["口", "口", "口"]),
    "森": ("Triangular", ["木", "木", "木"]),
    "淼": ("Triangular", ["水", "水", "水"]),
    "众": ("Triangular", ["人", "人", "人"]),
    "鑫": ("Triangular", ["金", "金", "金"]),
    "焱": ("Triangular", ["火", "火", "火"]),
    "磊": ("Triangular", ["石", "石", "石"]),
    "犇": ("Triangular", ["牛", "牛", "牛"]),
    "矗": ("Triangular", ["直", "直", "直"]),
    "麤": ("Triangular", ["鹿", "鹿", "鹿"]),
    "叠": ("Top-Bottom", ["又", "又", "又", "冖", "且"]),

    # --- Deeply nested characters (depth >= 5 and > 5 testing) ---
    # 瀛 (depth 6): 氵 + 嬴 -> 亡 + 亪 -> 口 + 凣 -> 月 + 贝 + 凡 (further nested)
    "嬴": ("Top-Bottom", ["亡", "冘"]),
    "冘": ("Top-Bottom", ["口", "凣"]),
    "凣": ("Left-Right", ["月", "贝", "凡"]),
    "凡": ("Enclosure", ["几", "丶"]),
    "瀛": ("Left-Right", ["氵", "嬴"]),
    # 鬱 (depth 6): 𣠽 + 缶/冖/鬯 -> multi-level nested tree
    "鬱": ("Top-Bottom", ["棥", "鬯"]),
    "棥": ("Left-Right", ["木", "缶", "木"]),
    "鬯": ("Top-Bottom", ["冖", "凵", "匕"]),
    "凵": ("Enclosure", ["凶", "彡"]),
    "凶": ("Enclosure", ["凵", "乂"]),
    # 齉 (depth 6): 鼻 + 囊
    "齉": ("Left-Right", ["鼻", "囊"]),
    "鼻": ("Top-Bottom", ["自", "畀"]),
    "畀": ("Top-Bottom", ["田", "丌"]),
    "囊": ("Top-Bottom", ["中", "冖", "𧘇"]),
    "𧘇": ("Top-Bottom", ["吕", "井", "衣"]),
    # 爨 (depth 6): 𦥯 + 冖 + 林 + 大 + 火
    "爨": ("Top-Bottom", ["𦥯", "𤇾"]),
    "𦥯": ("Top-Bottom", ["臼", "同"]),
    "𤇾": ("Top-Bottom", ["冖", "𤆍"]),
    "𤆍": ("Top-Bottom", ["林", "𤆌"]),
    "𤆌": ("Top-Bottom", ["大", "火"]),
    # 赣 (depth 5): 章 + 攵 / 贝
    "赣": ("Left-Right", ["章", "敃"]),
    "章": ("Top-Bottom", ["立", "早"]),
    "敃": ("Left-Right", ["攵", "贡"]),
    "贡": ("Top-Bottom", ["工", "贝"]),
    # 照 / 赢 / 攀 (depth 5)
    "攀": ("Top-Bottom", ["樊", "手"]),
    "樊": ("Top-Bottom", ["棥", "大"]),
    "赢": ("Top-Bottom", ["亡", "口", "凣"]),
    # Additional depth 5-7 compound characters (>5 levels evaluation)
    # 澡 / 藻 (depth 5-6): 藻 = 艹 + 澡 -> 氵 + 喿 -> 品 + 木 (where 品 = 口+口+口; add deeper chain)
    "喿": ("Top-Bottom", ["品", "木"]),
    "澡": ("Left-Right", ["氵", "喿"]),
    "藻": ("Top-Bottom", ["艹", "澡"]),
    # 操 / 燥 / 噪 (depth 4-5)
    "操": ("Left-Right", ["扌", "喿"]),
    "燥": ("Left-Right", ["火", "喿"]),
    "噪": ("Left-Right", ["口", "喿"]),
    # 镶 / 攘 / 壤 (depth 6): 钅/扌/土 + 襄 -> 亠+口+口+𧘇 -> 吕+井+衣 -> 口+口
    "襄": ("Top-Bottom", ["亠", "𠅤"]),
    "𠅤": ("Top-Bottom", ["吕", "𧘇"]),
    "镶": ("Left-Right", ["钅", "襄"]),
    "攘": ("Left-Right", ["扌", "襄"]),
    "壤": ("Left-Right", ["土", "襄"]),
    # 警 / 敬 / 惊 (depth 5)
    "敬": ("Left-Right", ["苟", "攵"]),
    "苟": ("Top-Bottom", ["艹", "句"]),
    "句": ("Enclosure", ["勹", "口"]),
    "警": ("Top-Bottom", ["敬", "言"]),
    "言": ("Top-Bottom", ["亠", "二", "口"]),
    # 藏 / 脏 (depth 6): 藏 = 艹 + 臧 -> 厂 + 爿 + 臣 + 戈 (hierarchical)
    "臧": ("Enclosure", ["厂", "𦣞"]),
    "𦣞": ("Left-Right", ["爿", "𦣝"]),
    "𦣝": ("Left-Right", ["臣", "戈"]),
    "藏": ("Top-Bottom", ["艹", "臧"]),
    # 灌 / 罐 / 欢 (depth 5-6)
    "雚": ("Top-Bottom", ["艹", "𨾴"]),
    "𨾴": ("Top-Bottom", ["吕", "隹"]),
    "灌": ("Left-Right", ["氵", "雚"]),
    "罐": ("Left-Right", ["缶", "雚"]),
    # 霸 / 露 / 雾 (depth 5-6)
    "靎": ("Top-Bottom", ["雨", "革"]),
    "霸": ("Top-Bottom", ["雨", "𩊠"]),
    "𩊠": ("Left-Right", ["革", "月"]),
    "露": ("Top-Bottom", ["雨", "路"]),
    "路": ("Left-Right", ["足", "各"]),
    "足": ("Top-Bottom", ["口", "龰"]),
    # 疆 / 僵 (depth 6)
    "畺": ("Top-Bottom", ["一", "𤰔"]),
    "𤰔": ("Top-Bottom", ["田", "𤰓"]),
    "𤰓": ("Top-Bottom", ["一", "𤰒"]),
    "𤰒": ("Top-Bottom", ["田", "一"]),
    "疆": ("Left-Right", ["弓", "畺"]),
    "僵": ("Left-Right", ["亻", "畺"]),
    # 戆 (depth 7!): 赣 + 心 (since 赣 -> 敃 -> 贡 -> 工/贝, 章 -> 立/早 -> 日/十)
    "戆": ("Top-Bottom", ["赣", "心"]),
    # 蠜 / 蘩 (depth 6-7): 艹 + 繁 -> 敏 + 糸 -> 每 + 攵
    "每": ("Top-Bottom", ["𠂉", "母"]),
    "敏": ("Left-Right", ["每", "攵"]),
    "繁": ("Top-Bottom", ["敏", "糸"]),
    "蘩": ("Top-Bottom", ["艹", "繁"]),
    # 瀛 extended deep sibling: 赢 / 嬴 / 瀛 / 灜
    "灜": ("Left-Right", ["氵", "瀛"]),
}


def get_structure_and_components(char: str) -> Tuple[str, List[str]]:
    """Return (structure_type, list_of_direct_children). Monograms return ('Independent', [])."""
    if char in IDS_MAP:
        stype, children = IDS_MAP[char]
        return stype, list(children)
    return "Independent", []


def is_monogram(char: str) -> bool:
    """Return True if char is an indivisible independent character/radical."""
    return char not in IDS_MAP


def get_component_set(char: str, max_depth: int = 10) -> Set[str]:
    """Collect all constituent radical/component codes of char recursively (C_A in Eq. 9)."""
    visited: Set[str] = set()

    def _dfs(node: str, depth: int):
        if node in visited or depth > max_depth:
            return
        stype, children = get_structure_and_components(node)
        if not children:
            visited.add(node)
            return
        for c in children:
            visited.add(c)
            _dfs(c, depth + 1)

    _dfs(char, 1)
    if not visited:
        visited.add(char)
    return visited


def get_tree_depth(char: str, _seen: Set[str] = None) -> int:
    """Compute true recursive decomposition depth of char (1 = monogram)."""
    if _seen is None:
        _seen = set()
    if char in _seen or char not in IDS_MAP:
        return 1
    _seen = _seen | {char}
    _, children = IDS_MAP[char]
    return 1 + max((get_tree_depth(c, _seen) for c in children), default=0)


def get_canonical_component_centroids(structure_type: str, num_parts: int) -> List[Tuple[float, float]]:
    """
    Canonical normalized 2D bounding-box centroids c(A_k) in [0, 1]^2 for sub-components
    under a given Chinese character spatial layout.
    """
    if num_parts <= 0:
        return [(0.5, 0.5)]
    if num_parts == 1:
        return [(0.5, 0.5)]
    if structure_type == "Left-Right":
        return [((i + 0.5) / num_parts, 0.5) for i in range(num_parts)]
    if structure_type == "Top-Bottom":
        return [(0.5, (i + 0.5) / num_parts) for i in range(num_parts)]
    if structure_type == "Enclosure":
        # Outer radical centered slightly upper-left/frame, inner core centered
        if num_parts == 2:
            return [(0.45, 0.45), (0.55, 0.55)]
        return [(0.45, 0.45)] + [(0.55, 0.45 + 0.15 * i) for i in range(num_parts - 1)]
    if structure_type == "Triangular":
        if num_parts == 3:
            return [(0.50, 0.25), (0.28, 0.72), (0.72, 0.72)]
        return [((i + 0.5) / num_parts, 0.5) for i in range(num_parts)]
    return [((i + 0.5) / num_parts, 0.5) for i in range(num_parts)]
