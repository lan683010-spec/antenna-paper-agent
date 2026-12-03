"""Role/version/access-aware knowledge routing with optional E5 semantic ranking."""

from __future__ import annotations

import math
import re
from typing import Any

from antenna_agent.knowledge.manage import load_visible_corpus
from antenna_agent.knowledge.policy import KnowledgeAccessPolicy, effective_shared_libraries
from antenna_agent.knowledge.schema import ROLE_TO_EVIDENCE, SOFTWARE_BOUND_ROLES
from antenna_agent.rag.keyword import query_terms, tokenize

# Chinese question terms → English retrieval anchors for official/sample docs.
# Keyword expansion is a supplement; semantic path must not depend only on this table.
_CN_EXPAND: dict[str, tuple[str, ...]] = {
    "自由空间": ("free", "space", "wavelength", "lambda"),
    "波长": ("wavelength", "lambda"),
    "半波": ("half-wave", "half", "wave", "dipole"),
    "偶极子": ("dipole",),
    "端口": ("port", "lumped"),
    "辐射": ("radiation", "boundary"),
    "边界": ("boundary", "radiation"),
    "积分": ("integration", "line"),
    "材料": ("material",),
    "手册": ("manual", "hfss"),
    "公式": ("formula", "wavelength"),
    "示例": ("example", "dipole"),
    "微带": ("patch", "microstrip", "substrate", "permittivity", "εr"),
    "贴片": ("patch", "microstrip"),
    "基板": ("substrate", "dielectric", "permittivity"),
    "轴比": ("axial", "ratio", "polarization"),
    "增益": ("gain", "directivity"),
    "带宽": ("bandwidth", "return", "loss", "vswr"),
    "阵列": ("array", "mutual", "coupling", "grating", "lobe", "scan"),
    "扫频": ("sweep", "interpolating", "delta", "mesh"),
    "栅瓣": ("grating", "lobe", "scan", "angle"),
    "波端口": ("wave", "port"),
    "极化": ("polarization", "cross-pol"),
    "回波损耗": ("return", "loss"),
    "网格": ("mesh",),
    # --- 磁电偶极子 / 馈电结构 ---
    "磁电偶极子": ("me", "dipole", "magneto-electric", "magnetoelectric"),
    "磁电": ("magneto-electric", "me", "dipole"),
    "电偶极子": ("electric", "dipole"),
    "双模": ("dual-mode", "dual", "mode"),
    "L形探针": ("l-shaped", "probe", "feed"),
    "L型探针": ("l-shaped", "probe", "feed"),
    "探针": ("probe", "feed"),
    "馈电": ("feed", "feeding", "probe"),
    "馈电网络": ("feed", "network", "feeding"),
    "巴伦": ("balun",),
    # --- 阵列 / 扫描盲点 ---
    "扫描盲点": ("scan", "blindness", "blind", "spot"),
    "盲点": ("blind", "spot", "scan", "blindness"),
    "色散方程": ("dispersion", "equation", "guided", "wave", "beta"),
    "色散": ("dispersion", "guided", "wave"),
    "导波": ("guided", "wave", "surface", "wave"),
    "表面波": ("surface", "wave"),
    "互耦": ("mutual", "coupling"),
    "耦合": ("coupling", "mutual"),
    "去耦": ("decoupling", "isolation"),
    "隔离度": ("isolation", "coupling"),
    "扫描角": ("scan", "angle"),
    "相控阵": ("phased", "array"),
    "子阵": ("subarray",),
    "阵元": ("element", "array"),
    "单元间距": ("element", "spacing", "pitch"),
    "周期边界": ("periodic", "boundary", "primary", "secondary", "master", "slave", "floquet"),
    "主从边界": ("master", "slave", "primary", "secondary", "periodic", "boundary"),
    "主边界": ("primary", "master", "periodic", "boundary"),
    "从边界": ("secondary", "slave", "periodic", "boundary"),
    "周期": ("period", "periodic", "unit", "cell"),
    "Floquet": ("floquet", "port", "periodic"),
    "floquet": ("floquet", "port", "periodic"),
    # --- 匹配 / 馈电 / 端口 ---
    "同轴": ("coaxial", "coax", "feed"),
    "同轴线": ("coaxial", "coax", "transmission", "line"),
    "特性阻抗": ("characteristic", "impedance", "z0"),
    "阻抗匹配": ("impedance", "matching", "match"),
    "匹配": ("matching", "match", "impedance"),
    "集总端口": ("lumped", "port"),
    "波导": ("waveguide",),
    "开口波导": ("open", "waveguide", "oewg"),
    "波导端口": ("waveguide", "port"),
    "缝隙": ("slot", "aperture"),
    "U槽": ("u-slot", "slot"),
    "U形槽": ("u-slot", "slot"),
    "口径": ("aperture",),
    "喇叭": ("horn",),
    "反射板": ("reflector", "ground", "plane"),
    "地板": ("ground", "plane"),
    "地平面": ("ground", "plane"),
    "镜像电流": ("image", "current", "cancellation"),
    "短路销钉": ("shorting", "pin", "via"),
    "销钉": ("pin", "via", "shorting"),
    "交叉极化": ("cross-pol", "cross", "polarization"),
    # --- 过孔 / 封装结构 ---
    "过孔": ("via", "hole", "plated"),
    "盲孔": ("blind", "via"),
    "埋孔": ("buried", "via"),
    "通孔": ("through", "via", "hole"),
    "玻璃通孔": ("tgv", "through", "glass", "via"),
    "反焊盘": ("antipad", "anti-pad", "clearance"),
    "焊盘": ("pad",),
    "空气槽": ("air", "groove", "cavity"),
    "微蛇形": ("meander", "serpentine"),
    "蛇形": ("meander", "serpentine"),
    "弯折": ("meander", "bend", "folded"),
    "折叠": ("folded", "dipole"),
    # --- 材料 / 基板 ---
    "介电常数": ("permittivity", "dielectric", "constant", "er", "εr"),
    "相对介电常数": ("permittivity", "dielectric", "constant", "er", "εr"),
    "损耗角正切": ("loss", "tangent", "tan", "delta", "tand"),
    "损耗角": ("loss", "tangent", "tan", "delta"),
    "介质损耗": ("dielectric", "loss", "tangent"),
    "趋肤": ("skin", "depth", "effect"),
    "电导率": ("conductivity", "sigma"),
    "罗杰斯": ("rogers", "ro4350b", "ro4003c"),
    "板材": ("substrate", "laminate", "material"),
    "介质基板": ("dielectric", "substrate"),
    "高频基板": ("rf", "substrate", "laminate"),
    "粘结片": ("bonding", "film", "prepreg"),
    "玻璃基板": ("glass", "substrate", "tgv"),
    "熔融石英": ("fused", "silica", "quartz"),
    "液晶聚合物": ("lcp", "liquid", "crystal", "polymer"),
    "聚四氟乙烯": ("ptfe", "teflon"),
    "厚度": ("thickness", "height"),
    # --- 封装 / 毫米波 ---
    "封装天线": ("aip", "antenna", "package", "packaging"),
    "系统级封装": ("sip", "system", "package"),
    "毫米波": ("millimeter", "wave", "mmwave", "mm-wave"),
    "太赫兹": ("terahertz", "thz"),
    "片上": ("on-chip", "chip"),
    # --- 贴片变体 / 微带 ---
    "堆叠贴片": ("stacked", "patch"),
    "叠层贴片": ("stacked", "patch"),
    "寄生贴片": ("parasitic", "patch"),
    "开槽贴片": ("slotted", "patch", "slot"),
    "圆极化": ("circular", "polarization", "cp"),
    "线极化": ("linear", "polarization"),
    "双极化": ("dual", "polarization"),
    "双频": ("dual-band", "dual", "frequency"),
    "宽带": ("wideband", "broadband", "bandwidth"),
    "小型化": ("miniaturization", "compact", "size"),
    "谐振长度": ("resonant", "length"),
    "谐振": ("resonant", "resonance"),
    "边缘场": ("fringing", "field", "edge"),
    "等效介电常数": ("effective", "permittivity", "eps"),
    "导波波长": ("guided", "wavelength", "lambda"),
    "微带线": ("microstrip", "line"),
    "传输线": ("transmission", "line"),
    "品质因数": ("quality", "factor"),
    "轴向比": ("axial", "ratio"),
    # --- HFSS / AEDT 求解与排障 ---
    "自适应网格": ("adaptive", "mesh"),
    "收敛": ("convergence", "delta"),
    "插值扫频": ("interpolating", "sweep"),
    "离散扫频": ("discrete", "sweep"),
    "快速扫频": ("fast", "sweep"),
    "求解设置": ("setup", "solution", "frequency"),
    "远场": ("far", "field", "farfield"),
    "近场": ("near", "field"),
    "无限大地": ("infinite", "ground", "plane"),
    "理想导体": ("pec", "perfect", "electric", "conductor"),
    "辐射边界": ("radiation", "boundary"),
    "完美匹配层": ("pml", "perfectly", "matched", "layer"),
    "重归一化": ("renorm", "renormalize", "renormimp", "impedance"),
    "积分线": ("integration", "line"),
    "特征模": ("eigenmode", "characteristic", "mode"),
    "模式": ("mode", "modes"),
    "相交": ("intersect", "intersection", "overlap"),
    "重叠": ("overlap", "intersect"),
    "材料覆盖": ("material", "override"),
    "布尔": ("boolean", "subtract", "unite", "intersect"),
    "相减": ("subtract", "boolean"),
    "合并": ("unite", "boolean"),
    "共形": ("conformal",),
    "钻孔": ("drill", "hole", "subtract"),
    "代理": ("proxy", "grpc", "http_proxy"),
    "卡死": ("stuck", "hang", "timeout"),
    "报错": ("error", "failed", "exception"),
    "排障": ("troubleshoot", "fix", "workaround"),
    "经验": ("experience", "playbook", "verified"),
    "锁": ("lock", "semaphore"),
    "超时": ("timeout",),
    "孤儿进程": ("orphan", "process", "terminate"),
    # --- 理论 / 指标 ---
    "方向图": ("radiation", "pattern"),
    "主瓣": ("main", "lobe"),
    "副瓣": ("sidelobe", "side", "lobe"),
    "波束宽度": ("beamwidth", "beam", "width"),
    "方向性": ("directivity",),
    "效率": ("efficiency",),
    "口径效率": ("aperture", "efficiency"),
    "有效面积": ("effective", "aperture", "area"),
    "弗里斯": ("friis", "transmission", "equation"),
    "雷达截面": ("rcs", "radar", "cross", "section"),
    "群延迟": ("group", "delay"),
    "群时延": ("group", "delay", "time-domain"),
    "时域": ("time-domain", "group", "delay", "ringing"),
    "振铃": ("ringing", "resistive", "loading", "vca-rl"),
    "指数渐变": ("exponential", "taper", "vivaldi"),
    "电阻加载": ("resistive", "loading", "vca-rl", "ringing"),
    "相位中心": ("phase", "center"),
    "驻波比": ("vswr", "swr", "standing", "wave", "ratio"),
    "史密斯圆图": ("smith", "chart"),
    "S参数": ("s-parameter", "s11", "scattering"),
    "s参数": ("s-parameter", "s11", "scattering"),
    "散射参数": ("scattering", "parameter", "s-parameter"),
    "插入损耗": ("insertion", "loss"),
    "耦合器": ("coupler",),
    "功分器": ("power", "divider", "splitter"),
    "滤波器": ("filter",),
    # --- 前沿 / 文献 ---
    "技术进展": ("advances", "progress", "recent", "survey"),
    "研究进展": ("advances", "progress", "recent", "survey"),
    "最新进展": ("advances", "recent", "state-of-the-art"),
    "综述": ("survey", "review"),
    "前沿": ("frontier", "state-of-the-art", "sota", "recent"),
    "超表面": ("metasurface", "metamaterial"),
    "超材料": ("metamaterial", "metasurface"),
    "智能反射面": ("ris", "reconfigurable", "intelligent", "surface"),
    "可重构": ("reconfigurable",),
    "频率选择表面": ("fss", "frequency", "selective", "surface"),
    "透镜": ("lens", "luneburg", "rotman"),
    "反射阵": ("reflectarray",),
    "透射阵": ("transmitarray",),
    "基片集成波导": ("siw", "substrate", "integrated", "waveguide"),
    "缺陷地": ("dgs", "defected", "ground", "structure"),
    "天线": ("antenna",),
}


def infer_question_roles(question: str) -> list[str]:
    q = question.lower()
    roles: list[str] = []
    if any(k in q for k in ("p01", "benchmark", "黄金基准", "基准")):
        roles.append("benchmark")
    if re.search(r"\btable\s+(?:[ivxlcdm]+|\d+)\b", q) or any(
        k in q
        for k in (
            "paper",
            "target size",
            "from paper",
            "paper dimension",
            "explicit dimension",
            "论文",
            "目标尺寸",
            "表 i",
        )
    ):
        roles.append("target_paper")
    if any(k in question for k in ("自由空间", "波长", "半波", "理论", "轴比", "增益", "带宽", "微带", "贴片", "基板", "极化", "回波损耗", "时域", "群时延", "振铃", "指数渐变", "电阻加载", "同轴线", "特性阻抗", "半径比", "磁电偶极子", "互补辐射", "栅瓣", "扫描盲点", "阵列因子", "互耦", "方向性", "传输公式", "截止频率")) or "chu" in q or any(
        k in q
        for k in (
            "wavelength",
            "vivaldi",
            "vca",
            "vca-rl",
            "group delay",
            "ringing",
            "exponential taper",
            "resistive loading",
            "time-domain",
            "lambda",
            "half-wave",
            "half wave",
            "theory",
            "estimate",
            "ieee std 145",
            "axial ratio",
            "directivity",
            "gain",
            "bandwidth",
            "vswr",
            "return loss",
            "polarization",
            "cross-pol",
            "microstrip",
            "patch",
            "substrate",
            "permittivity",
            "εr",
        )
    ):
        roles.append("theory")
    coax_theory_only = (
        "coaxial" in q
        and any(k in question for k in ("特性阻抗", "半径比", "公式"))
        and not any(k in q for k in ("hfss", "port", "boundary", "mesh", "aedt"))
        and not any(k in question for k in ("端口", "边界", "网格"))
    )
    if any(k in question for k in ("端口", "辐射", "边界", "手册", "扫频", "网格")) or any(
        k in q
        for k in (
            "lumped port",
            "wave port",
            "probe",
            "integration line",
            "radiation",
            "boundary",
            "pml",
            "hfss",
            "manual",
            "setup",
            "sweep",
            "interpolating",
            "delta s",
            "mesh",
        )
    ) or ("coaxial" in q and not coax_theory_only):
        roles.append("solver_manual")
    if any(k in q for k in ("pyaedt", "api", "create_box", "modeler", "lumped_port(", "aedt")) or any(
        k in q
        for k in (
            "insertfrequencysweep",
            "create_frequency_sweep",
            "create_linear_step_sweep",
            "create_setup",
            "wave_port",
            "lumped_port",
            "get_expression_data",
            "renormimp",
            "subtract(",
            "create_cylinder",
            "add_material",
            "create_polyline",
            "create_equationbased_curve",
            "cover_lines",
            "assign_lumped_rlc_to_sheet",
            "create_lumped_rlc_between_objects",
            "__setitem__",
            "sweep_along_vector",
            "thicken_sheet",
            "insertfrequency",
        )
    ):
        roles.append("api_reference")
    if any(
        k in question
        for k in (
            "基板材料",
            "介质基板",
            "高频基板",
            "高频板材",
            "介电常数",
            "损耗角",
            "材料参数",
            "数据手册",
            "材料库",
            "板材参数",
        )
    ) or any(
        k in q
        for k in (
            "rogers",
            "ro4350",
            "ro4003",
            "ro4450",
            "rt/duroid",
            "duroid",
            "taconic",
            "tly-5",
            "isola",
            "astra mt",
            "fr4",
            "fused silica",
            "loss tangent",
            "dielectric constant",
            "substrate material",
            "material datasheet",
            "datasheet",
            "tgv",
            "lcp",
        )
    ):
        roles.append("material_datasheet")
    if any(
        k in question
        for k in (
            "报错",
            "怎么修",
            "怎么办",
            "排障",
            "踩坑",
            "实测",
            "经验",
            "卡死",
            "相交",
            "超时",
            "锁死",
            "孤儿进程",
        )
    ) or any(
        k in q
        for k in (
            "error",
            "failed",
            "failure",
            "fix",
            "troubleshoot",
            "workaround",
            "intersect",
            "stuck",
            "hang",
            "timeout",
            "playbook",
            "verified experience",
            "how to fix",
            "semaphore",
            "orphan",
        )
    ):
        roles.append("validated_experience")
    if any(
        k in question
        for k in (
            "技术进展",
            "研究进展",
            "最新进展",
            "前沿",
            "综述",
            "文献调研",
            "文献卡",
            "文献进展",
            "对标",
            "调研",
        )
    ) or any(
        k in q
        for k in (
            "sota",
            "state-of-the-art",
            "state of the art",
            "survey",
            "recent advances",
            "advances",
            "millimeter-wave phased array",
            "wide-angle scanning",
            "decoupled magneto-electric",
            "literature review",
            "literature card",
            "doi:",
            "10.1109",
        )
    ):
        roles.append("literature_advance")
    if any(
        k in q
        for k in (
            "array",
            "mutual coupling",
            "grating lobe",
            "scan angle",
            "阵列",
            "互耦",
            "栅瓣",
            "扫描角",
        )
    ):
        if "theory" not in roles:
            roles.append("theory")
    if any(k in question for k in ("示例", "模板")) or any(
        k in q for k in ("example", "dipole demo", "3d component", "template")
    ):
        roles.append("modeling_example")
    if not roles:
        roles = ["theory", "solver_manual", "api_reference"]
    return roles


_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "for",
        "to",
        "of",
        "in",
        "on",
        "is",
        "be",
        "as",
        "at",
        "by",
        "with",
        "from",
        "this",
        "that",
        "into",
        "not",
        "no",
        "do",
        "does",
        "can",
        "how",
        "what",
        "when",
        "where",
        "which",
        "should",
        "must",
        "的",
        "是",
        "和",
        "与",
        "在",
        "了",
        "吗",
        "什么",
        "如何",
    }
)


def expand_query_terms(question: str) -> list[str]:
    terms = [t for t in query_terms(question) if t not in _STOPWORDS]
    expanded: list[str] = list(terms)
    for cn, en_terms in _CN_EXPAND.items():
        if cn in question:
            expanded.extend(en_terms)
    seen: set[str] = set()
    out: list[str] = []
    for t in expanded:
        key = t.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def _keyword_score(question: str, text: str) -> tuple[float, tuple[str, ...]]:
    terms = expand_query_terms(question)
    if not terms:
        return 0.0, ()
    body = text.lower()
    matched = tuple(t for t in terms if t in body)
    return (len(matched) / len(terms)), matched


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0 or nb <= 0:
        return 0.0
    return float(dot / (na * nb))


def _try_semantic_rank(
    question: str,
    filtered: list[dict[str, Any]],
    *,
    embedder: Any | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rank already access/role/version-filtered chunks with E5 when available."""
    meta: dict[str, Any] = {
        "method": "keyword",
        "vector_attempted": False,
        "vector_ok": False,
        "degraded": False,
        "degrade_reason": None,
    }
    if embedder is None:
        return [], meta
    meta["vector_attempted"] = True
    try:
        q_vec = embedder.embed_queries([question])[0]
        passages = [str(c.get("text") or "")[:2000] for c in filtered]
        if not passages or any(not p.strip() for p in passages):
            meta["degraded"] = True
            meta["degrade_reason"] = "empty_passage"
            return [], meta
        p_vecs = embedder.embed_passages(passages)
        ranked: list[dict[str, Any]] = []
        for chunk, vec in zip(filtered, p_vecs):
            score = _cosine(q_vec, vec)
            ranked.append(
                {
                    **chunk,
                    "score": score,
                    "matched_terms": [],
                    "rank_method": "e5",
                    "evidence_kind": chunk.get("evidence_kind")
                    or ROLE_TO_EVIDENCE.get(str(chunk.get("knowledge_role")), "example_hint"),
                }
            )
        ranked.sort(key=lambda r: r["score"], reverse=True)
        meta["method"] = "e5"
        meta["vector_ok"] = True
        if hasattr(embedder, "info"):
            meta["embedding_model_id"] = getattr(embedder.info, "model_id", None)
            meta["embedding_revision"] = getattr(embedder.info, "revision", None)
        return ranked, meta
    except Exception as exc:  # noqa: BLE001
        meta["degraded"] = True
        meta["degrade_reason"] = f"{type(exc).__name__}: {exc}"
        meta["vector_ok"] = False
        return [], meta


def _locator_fields(hit: dict[str, Any]) -> dict[str, Any]:
    """Preserve real source/locator fields; do not invent URL fragments or PDF pages."""
    source_url = hit.get("source_url") or hit.get("source_url_hint")
    anchor = hit.get("anchor") or hit.get("heading") or hit.get("section")
    locator_kind = hit.get("locator_kind")
    if not locator_kind:
        if hit.get("content_format") == "html" or (
            isinstance(hit.get("extraction_method"), str)
            and "html" in str(hit.get("extraction_method"))
        ):
            locator_kind = "html_anchor" if anchor else "html_structure"
        elif hit.get("page") not in (None, "", 1) or hit.get("extraction_method") == "pdf":
            locator_kind = "pdf_page"
        elif anchor:
            locator_kind = "structure_heading"
        else:
            locator_kind = "chunk_id"
    locator = hit.get("locator")
    if not locator:
        if locator_kind == "html_anchor" and source_url and anchor and not str(anchor).startswith("#"):
            # Only form a fragment when source_url is a real URL and anchor is an id.
            if isinstance(source_url, str) and source_url.startswith(("http://", "https://")):
                locator = f"{source_url}#{anchor}"
            else:
                locator = f"anchor:{anchor}"
        elif locator_kind == "html_anchor" and anchor:
            locator = f"anchor:{anchor}"
        elif locator_kind == "pdf_page":
            locator = f"page:{hit.get('page')}"
        elif anchor:
            locator = f"heading:{anchor}"
        else:
            locator = f"chunk:{hit.get('chunk_id')}"
    out = {
        "source_id": hit.get("source_id"),
        "source_url": source_url,
        "source_url_hint": hit.get("source_url_hint") or source_url,
        "path_rel": hit.get("path_rel"),
        "anchor": anchor,
        "heading": hit.get("heading") or anchor,
        "section": hit.get("section") or hit.get("heading") or anchor,
        "locator_kind": locator_kind,
        "locator": locator,
        "content_format": hit.get("content_format"),
        "extraction_method": hit.get("extraction_method"),
    }
    return {k: v for k, v in out.items() if v not in (None, "")}


def hits_to_context_blocks(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for hit in hits:
        page = hit.get("page")
        # HTML structure locators must not pretend to be PDF page=1 by default.
        if page in (None, "") and (
            hit.get("content_format") == "html"
            or (isinstance(hit.get("extraction_method"), str) and "html" in str(hit.get("extraction_method")))
        ):
            page = None
        elif page in (None, ""):
            page = 1
        block = {
            "evidence_id": hit.get("evidence_id"),
            "chunk_id": hit.get("chunk_id"),
            "case_id": hit.get("case_id") or hit.get("library_id") or "shared",
            "doc_id": hit.get("doc_id") or hit.get("source_id"),
            "page": page,
            "source_hash": hit.get("source_hash"),
            "processing_version": hit.get("processing_version"),
            "revision_id": hit.get("revision_id"),
            "semantic_digest": hit.get("semantic_digest"),
            "knowledge_role": hit.get("knowledge_role"),
            "evidence_kind": hit.get("evidence_kind"),
            "aedt_version": hit.get("aedt_version"),
            "pyaedt_version": hit.get("pyaedt_version"),
            "score": hit.get("score"),
            "text": hit.get("text") or hit.get("excerpt") or "",
            "paper_explicit": False,
        }
        block.update(_locator_fields(hit))
        blocks.append(block)
    return blocks


def route_query(
    workspace,
    question: str,
    *,
    policy: KnowledgeAccessPolicy | None = None,
    case_id: str | None = None,
    roles: list[str] | None = None,
    aedt_version: str | None = None,
    pyaedt_version: str | None = None,
    top_k: int = 5,
    allow_shared: bool | None = None,
    allowed_libraries: list[str] | None = None,
    embedder: Any | None = None,
    prefer_semantic: bool = True,
) -> dict[str, Any]:
    """Filter by trusted policy / role / version then rank.

    Access and role filters run before relevance truncation. Semantic E5 ranking
    is used when an embedder is provided and cache loads; otherwise keyword
    ranking runs with an explicit degrade marker (never claimed as vector pass).
    """
    if policy is None:
        from antenna_agent.knowledge.policy import KnowledgeAccessPolicy as KAP

        allow = True if allow_shared is None else bool(allow_shared)
        libs = frozenset(x.lower() for x in (allowed_libraries or []))
        if allow and not libs:
            libs = frozenset()
            allow = False if allow_shared is False else allow
        if allow_shared is False:
            allow = False
            libs = frozenset()
        policy = KAP(
            case_id=case_id,
            allow_shared=allow,
            allowed_libraries=libs,
            aedt_version=aedt_version,
            pyaedt_version=pyaedt_version,
        )
    else:
        case_id = policy.case_id
        if aedt_version is None:
            aedt_version = policy.aedt_version
        if pyaedt_version is None:
            pyaedt_version = policy.pyaedt_version

    wanted = roles or infer_question_roles(question)
    allowed_libs = effective_shared_libraries(policy, workspace)
    corpus, freshness_notes = load_visible_corpus(workspace, policy)

    filtered: list[dict[str, Any]] = []
    reject_reasons: list[str] = list(freshness_notes)
    for chunk in corpus:
        role = chunk.get("knowledge_role")
        if role not in wanted:
            continue
        # Version filters bind only to software-bound roles. Software-independent
        # roles (theory / material_datasheet / literature_advance / target_paper /
        # supplement) must never be rejected for lacking a solver version.
        version_bound = role in SOFTWARE_BOUND_ROLES and (
            role != "validated_experience"
            or bool(chunk.get("aedt_version") or chunk.get("pyaedt_version"))
        )
        if version_bound and aedt_version:
            chunk_ver = chunk.get("aedt_version")
            if not chunk_ver:
                reject_reasons.append(
                    f"{chunk.get('source_id')}: aedt_version unknown; not exact match"
                )
                continue
            if chunk_ver != aedt_version:
                reject_reasons.append(
                    f"{chunk.get('source_id')}: aedt_version {chunk_ver} != {aedt_version}"
                )
                continue
        if version_bound and pyaedt_version:
            chunk_ver = chunk.get("pyaedt_version")
            if not chunk_ver:
                reject_reasons.append(
                    f"{chunk.get('source_id')}: pyaedt_version unknown; not exact match"
                )
                continue
            if chunk_ver != pyaedt_version:
                reject_reasons.append(f"{chunk.get('source_id')}: pyaedt_version mismatch")
                continue
        if chunk.get("scope") == "case" and (not case_id or chunk.get("case_id") != case_id):
            continue
        filtered.append(chunk)

    ranking_meta: dict[str, Any] = {
        "method": "keyword",
        "vector_attempted": False,
        "vector_ok": False,
        "degraded": False,
        "degrade_reason": None,
    }
    ranked: list[dict[str, Any]] = []
    if prefer_semantic and filtered and embedder is not None:
        try:
            from antenna_agent.knowledge.vector_index import search_filtered_knowledge

            ranked, ranking_meta = search_filtered_knowledge(
                workspace, question, filtered, embedder=embedder, top_k=top_k
            )
        except Exception as exc:  # noqa: BLE001
            ranking_meta = {
                "method": "chroma_error",
                "vector_attempted": True,
                "vector_ok": False,
                "degraded": True,
                "degrade_reason": f"{type(exc).__name__}: {exc}",
            }
            ranked = []
    if prefer_semantic and filtered and not ranked:
        ranked, ranking_meta = _try_semantic_rank(question, filtered, embedder=embedder)

    if not ranked:
        for chunk in filtered:
            score, matched = _keyword_score(question, str(chunk.get("text") or ""))
            ranked.append(
                {
                    **chunk,
                    "score": score,
                    "matched_terms": list(matched),
                    "rank_method": "keyword",
                    "evidence_kind": chunk.get("evidence_kind")
                    or ROLE_TO_EVIDENCE.get(str(chunk.get("knowledge_role")), "example_hint"),
                }
            )
        ranked.sort(key=lambda r: r["score"], reverse=True)
        if ranking_meta.get("vector_attempted") and not ranking_meta.get("vector_ok"):
            ranking_meta["method"] = "keyword_degraded"
        else:
            ranking_meta["method"] = "keyword"

    if ranking_meta.get("method") == "e5":
        hits = [r for r in ranked if r["score"] > 0.15][:top_k]
        if not hits:
            # Fall back to keyword if semantic scores are all weak.
            ranked = []
            for chunk in filtered:
                score, matched = _keyword_score(question, str(chunk.get("text") or ""))
                ranked.append(
                    {
                        **chunk,
                        "score": score,
                        "matched_terms": list(matched),
                        "rank_method": "keyword_after_weak_e5",
                        "evidence_kind": chunk.get("evidence_kind")
                        or ROLE_TO_EVIDENCE.get(
                            str(chunk.get("knowledge_role")), "example_hint"
                        ),
                    }
                )
            ranked.sort(key=lambda r: r["score"], reverse=True)
            ranking_meta["method"] = "keyword_after_weak_e5"
            hits = [r for r in ranked if r["score"] > 0][:top_k]
    else:
        hits = [r for r in ranked if r["score"] > 0][:top_k]

    stop_reason = None
    if not policy.allow_shared and not any(c.get("scope") == "case" for c in corpus):
        if not corpus:
            stop_reason = "no_active_sources"
    if stop_reason is None:
        if not corpus:
            stop_reason = "no_active_sources"
        elif not filtered:
            stop_reason = "role_or_version_filter_empty"
        elif not hits:
            stop_reason = "no_keyword_hit"

    hit_rows = []
    for h in hits:
        row = {
            "source_id": h.get("source_id"),
            "chunk_id": h.get("chunk_id"),
            "evidence_id": h.get("evidence_id"),
            "revision_id": h.get("revision_id"),
            "semantic_digest": h.get("semantic_digest"),
            "knowledge_role": h.get("knowledge_role"),
            "evidence_kind": h.get("evidence_kind"),
            "version": h.get("version"),
            "aedt_version": h.get("aedt_version"),
            "pyaedt_version": h.get("pyaedt_version"),
            "source_hash": h.get("source_hash"),
            "processing_version": h.get("processing_version"),
            "score": h.get("score"),
            "matched_terms": h.get("matched_terms"),
            "rank_method": h.get("rank_method"),
            "gaps": h.get("gaps"),
            "heading": h.get("heading"),
            "text": h.get("text"),
            "excerpt": str(h.get("text") or "")[:800],
            "case_id": h.get("case_id"),
            "library_id": h.get("library_id"),
            "doc_id": h.get("doc_id") or h.get("source_id"),
            "page": h.get("page"),
            "paper_explicit": False,
            "content_format": h.get("content_format"),
            "extraction_method": h.get("extraction_method"),
            "path_rel": h.get("path_rel"),
            "source_url": h.get("source_url") or h.get("source_url_hint"),
            "source_url_hint": h.get("source_url_hint") or h.get("source_url"),
            "anchor": h.get("anchor") or h.get("heading") or h.get("section"),
        }
        row.update(_locator_fields(row))
        if row.get("page") in (None, "") and row.get("locator_kind") not in {
            "html_anchor",
            "html_structure",
        }:
            row["page"] = 1
        hit_rows.append(row)
    blocks = hits_to_context_blocks(hit_rows)
    return {
        "ok": True,
        "question": question,
        "case_id": case_id,
        "inferred_roles": wanted if roles is None else None,
        "requested_roles": wanted,
        "allow_shared": policy.allow_shared,
        "allowed_shared_libraries": allowed_libs,
        "hits": hit_rows,
        "context_blocks": blocks,
        "new_evidence_ids": [b["evidence_id"] for b in blocks if b.get("evidence_id")],
        "reject_notes": reject_reasons[:40],
        "stop_reason": stop_reason,
        "needs_evidence": stop_reason is not None,
        "ranking": ranking_meta,
        "note": (
            "Trusted policy ∩ role/version/access filters precede ranking. "
            "E5 scores are relevance only, not authority. "
            "Keyword expansion ≠ semantic vector pass. "
            "Theory/example values are never paper_explicit."
        ),
    }
