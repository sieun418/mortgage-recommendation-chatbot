from __future__ import annotations
import os, re, json, sqlite3, sys
from typing import List, Dict, Any, Optional, Tuple, Literal
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, conlist, conint, confloat, root_validator
from openai import OpenAI
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationSummaryBufferMemory
from langchain.memory import ConversationSummaryBufferMemory
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import ToolMessage
from langchain.schema import HumanMessage, AIMessage
from typing import Optional, List, Dict, Any
##############################################################################################################

load_dotenv()
try:
    openai = OpenAI(api_key=os.getenv("OPENAI_API_KEY")) ## OpenAI 사용
except Exception:
    pass

##############################################################################################################
## DB 경로 설정
PRODUCT_DB_PATH = os.path.join(os.getcwd(), "bank_product_terms.db") ###################---------DB Update 필요!!! 필수 서류!!!!!
POLICY_DB_PATH = os.path.join(os.getcwd(), "bank_policy_terms.db")

## 컬럼 목록
REQUIRED_COLS = [
    "bank", # 은행 명
    "product", # 상품 명
    "locked_min", "locked_max",  # 고정금리 범위
    "adaptive_min", "adaptive_max",  # 변동금리 범위
    "max_ltv", # 최대 담보인정비율(LTV)
    "doc_path", "doc_text" # 상품 문서의 정보
]

##############################################################################################################
# --- Pydantic V2 데이터 구조 정의 및 유틸리티 함수 ---
##############################################################################################################

class ReasoningStep(BaseModel):
    """추천 과정의 단계와 상세 내용을 기록"""
    step: str
    detail: str

## data 처리를 위한 utility Function

def _parse_term_years(term_str: str) -> int:
    """대출 기간에서 숫자만 추출"""
    m = re.search(r'(\d+)', term_str)
    return int(m.group(1)) if m else 20

def _parse_annual_income(income_str: str) -> float:
    """연소득 범위 중간값을 계산 (만원 단위)"""
    nums = re.findall(r'\d+', income_str)
    if not nums:
        return 0.0

    incomes = [float(n) * 10000.0 for n in nums if float(n) > 0]
    if not incomes:
        return 0.0

    return sum(incomes) / len(incomes)

def _get_region_grade(address: str) -> Literal["규제지역", "비규제지역"]:
    """
    주소 기반 규제 지역 등급을 추출
    근거 자료 - 「주택시장 안정화 대책」 발표 - 국토교통부(2025.10.15)
    https://www.molit.go.kr/USR/NEWS/m_71/dtl.jsp?lcmspage=11&id=95091308
    """

    ## 규제지역 : 투기지역, 투기과열지구, 조정대상지역, 분양가상한제 적용지역
    TUGI_LIST = [
        "서울시", ## 서울시 25개구 전역

        ## 경기 12개 지역
        "과천시", "광명시", "수원시 영통구", "수원시 장안구", "수원시 팔달구",
        "성남시 분당구", "성남시 수정구", "성남시 중원구", "안양시 동안구", "용인시 수지구",
        "의왕시", "하남시"
    ]
    if any(k in address for k in TUGI_LIST):
        return "규제지역"

    ## 비규제지역
    return "비규제지역"


def _determine_borrower_type(user: UserInput) -> Literal["생애최초고객", "일반대출고객"]:
    """생애최초/일반 고객 유형 결정"""

    ## 생애최초, 세대 구성원 모두 과거 주택 소유 이력 X
    if user.is_first_homebuyer and user.houses_owned == 0:
        return "생애최초고객"

    ## 생에최초 대출이 아닌 일반 고객, (1주택자 기준)
    return "일반대출고객"


# 내부 로직 유지를 위한 UserInput 확장 모델 (실제 사용자 입력은 간소화)
class UserInput(BaseModel):
    """사용자 입력 정보"""
    house_price: confloat(ge=10000)
    desired_loan_amount: confloat(ge=10000)
    loan_term_years: conint(ge=1, le=50)
    annual_income: confloat(ge=0)
    houses_owned: conint(ge=0)
    is_first_homebuyer: bool
    property_type: str
    house_address: str
    fixed_or_variable_pref: Literal["고정", "변동"] = Field("고정", description="선호하는 금리 유형 (고정/변동)")

class RecItemLLM(BaseModel):
    """LLM 출력을 위한 추천 항목 모델"""
    bank: str = Field(description="은행 이름")
    product: str = Field(description="상품 이름")
    rate_range: str = Field(description="예상 금리 범위 (예: 3.5%~4.8%)")
    why: str = Field(description="이 상품을 추천하는 1~2문장의 이유")


class RecItem(BaseModel):
    """최종 추천 항목 정보"""
    bank: str
    product: str
    term_years: Optional[int]
    rate_min: Optional[float]
    rate_max: Optional[float]
    rate_range: str
    estimated_monthly_payment: confloat(ge=0)
    estimated_dsr: confloat(ge=0)
    max_possible_loan: confloat(ge=0)
    score: confloat(ge=0)
    why: str
    documents_required: str = Field(description="상품 제출 서류 목록 요약")
    evidence: List[str] = Field(default_factory=list, description="RAG를 통해 검색된 근거 텍스트")


class RecOutput(BaseModel):
    """최종 추천 결과"""
    user: UserInput
    reasoning_chain: conlist(ReasoningStep)
    recommendations: conlist(RecItem)

##############################################################################################################
# --- 유틸리티 및 RAG 코퍼스 로딩
##############################################################################################################

def _normalize(v):
    """벡터를 정규화"""
    v = np.array(v, dtype="float32")
    n = (v ** 2).sum() ** 0.5
    return v / (n + 1e-12)


def chunk_text(text: str, max_chars: int = 400) -> List[str]:
    """요청된 chunk_text 함수 구현"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    chunks: List[str] = []
    buf: List[str] = []
    cur_len = 0

    for line in lines:
        if cur_len + len(line) > max_chars and buf:
            chunks.append("\n".join(buf).strip())
            buf = [line]
            cur_len = len(line)
        else:
            buf.append(line)
            cur_len += len(line)

    if buf:
        chunks.append("\n".join(buf).strip())

    return [c for c in chunks if c]


def embed_texts(texts: List[str]) -> np.ndarray:
    """OpenAI Embedding을 사용하여 텍스트 리스트를 임베딩"""
    if not texts:
        return np.zeros((0, 1536), dtype=np.float32)

    try:
        resp = openai.embeddings.create(
            model="text-embedding-3-small", ### OpenAI Embedding model ###
            input=texts,
        )
        vectors = [d.embedding for d in resp.data]
        return np.array(vectors, dtype=np.float32)

    except Exception as e:
        pass


def cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """두 벡터 집합의 코사인 유사도를 계산 (a: N x D, b: D)."""
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0] if a.ndim > 1 else 0,), dtype=np.float32)
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    b_normed = b / (np.linalg.norm(b) + 1e-8)
    return np.dot(a_norm, b_normed)


def load_policy_corpus_from_db() -> None:
    """정책 DB에서 텍스트를 로드하여 전역 코퍼스를 설정"""
    global POLICY_CORPUS, POLICY_CHUNKS

    if not os.path.exists(POLICY_DB_PATH):
        POLICY_CORPUS = ""
        POLICY_CHUNKS = []
        return

    try:
        conn = sqlite3.connect(POLICY_DB_PATH)
        tables_df = pd.read_sql_query(
            "SELECT name FROM sqlite_master WHERE type='table';",
            conn,
        )
        table_names = [
            name for name in tables_df["name"].tolist()
            if not name.startswith("sqlite_")
        ]
        all_text_series: List[pd.Series] = []

        for name in table_names:
            try:
                df_t = pd.read_sql_query(f'SELECT * FROM "{name}"', conn)

                text_series = None
                for cand in ["policy_text", "content", "raw_text", "text", "내용"]:
                    if cand in df_t.columns:
                        text_series = df_t[cand].astype(str)
                        break
                if text_series is None:
                    text_cols = [c for c in df_t.columns if df_t[c].dtype == "object"]
                    if text_cols:
                        text_series = df_t[text_cols].astype(str).agg(" ".join, axis=1)

                if text_series is not None:
                    all_text_series.append(text_series)
            except Exception:
                continue

        conn.close()

        if all_text_series:
            merged = pd.concat(all_text_series, ignore_index=True)
            POLICY_CORPUS = "\n\n".join(merged.tolist())
            POLICY_CHUNKS = chunk_text(POLICY_CORPUS, max_chars=400)
        else:
            POLICY_CORPUS = ""
            POLICY_CHUNKS = []

    except Exception:
        POLICY_CORPUS = ""
        POLICY_CHUNKS = []


def retrieve_terms_for_product(row: pd.Series) -> str:
    """
    상품 텍스트(doc_text)와 정책 텍스트를 결합하여 RAG에 사용할 핵심 문서를 검색

    """
    global POLICY_CHUNKS

    product_text = str(row.get("doc_text", "") or "")
    product_chunks = chunk_text(product_text, max_chars=400)
    policy_chunks = POLICY_CHUNKS or []

    all_chunks = product_chunks + policy_chunks
    if not all_chunks:
        return ""

    emb_chunks = embed_texts(all_chunks)

    query = (
        "이 주택담보대출 상품의 대출 대상, 대출 한도(LTV), 금리, 상환 방식, "
        "중도상환수수료, 규제지역별 규제 조건 등 핵심 조건과 정책을 알고 싶다."
    )
    emb_query = embed_texts([query])[0]

    sims = cosine_sim(emb_chunks, emb_query)
    if sims.size == 0:
        return ""

    top_k = min(3, len(all_chunks))
    top_idx = np.argsort(sims)[::-1][:top_k]
    selected = [all_chunks[i] for i in top_idx]
    return "\n\n".join(selected)

    doc_text = row.get("doc_text", "")
    if not doc_text:
        return "근거 텍스트 없음."

    chunks = chunk_text(doc_text, max_chars=400) # doc_text의 청크를 근거로 사용

    evidence = "\n\n".join(chunks[:3]) # 상위 3개 청크만 반환 ## 확인 용도
    return evidence


##############################################################################################################
# --- 2. 정책 LTV, DSR, 상환액 계산 (강화된 로직 적용) ---
##############################################################################################################

def compute_policy_ltv_and_reason(user: UserInput) -> Tuple[float, str, float]:

    borrower_type = _determine_borrower_type(user)
    region_grade = _get_region_grade(user.house_address)

    if borrower_type == "생애최초고객":
        base_ltv_rate = 0.70
    elif region_grade == "비규제지역":
        base_ltv_rate = 0.70
    else:
        base_ltv_rate = 0.40
    ltv_limit = user.house_price * base_ltv_rate

    statutory_max = 9_999_999_999 ## 법정 최대 한도 산정
    if region_grade == "규제지역":
        if user.house_price <= 1_500_000_000:
            statutory_max = 600_000_000
        elif user.house_price <= 2_500_000_000:
            statutory_max = 400_000_000
        else:
            statutory_max = 200_000_000

    max_loan_ltv_cap = min(ltv_limit, statutory_max)
    ## 정책 LTV 한도의 산정 방식에 대한 근거 ##
    reason = (
        f"주소({user.house_address})는 [{region_grade}]입니다. "
        f"[{borrower_type}] 으로 LTV {base_ltv_rate * 100:.1f}%를 적용했습니다. \n"
        f"주택가격 {user.house_price:,.0f}원 기준 LTV 한도는 {ltv_limit:,.0f}원이며, \n"
        f"법정 최대한도 {statutory_max:,.0f}원을 적용하여 최종 LTV/CAP 한도는 {max_loan_ltv_cap:,.0f}원으로 산정되었습니다. \n"
    )
    return max_loan_ltv_cap, reason, base_ltv_rate


def calc_monthly_payment(
        principal: float,
        annual_rate: float,
        years: int,
) -> float:
    if annual_rate <= 0 or years <= 0:
        return principal / max(years * 12, 1)
    r = annual_rate / 12
    n = years * 12
    return principal * (r * (1 + r) ** n) / ((1 + r) ** n - 1)


def compute_dsr_eligibility(
        annual_income: float,
        desired_loan: float,
        rate: float,
        term_years: int,
        dsr_limit: float = 0.4,  # 은행권 DSR 40% 기준
        ) -> Tuple[float, float]:

    if annual_income <= 0 or term_years <= 0 or rate <= 0:
        return 0.0, 0.0
    monthly_payment = calc_monthly_payment(desired_loan, rate, term_years)
    annual_debt_service = monthly_payment * 12
    dsr = annual_debt_service / annual_income
    max_annual_debt_service = annual_income * dsr_limit
    r = rate / 12
    n = term_years * 12
    monthly_installment_factor = (r * (1 + r) ** n) / ((1 + r) ** n - 1)
    if monthly_installment_factor == 0:
        max_loan_dsr = 0.0
    else:
        max_loan_dsr = max_annual_debt_service / (monthly_installment_factor * 12)
    return dsr, max_loan_dsr


##############################################################################################################
# --- SQLite 데이터 추출 및 가공 ---
##############################################################################################################
## 고정금리
RE_LOCKED_RANGE = re.compile(
    r'locked_rate_scheme\s*:\s*(?:floor_rate_value\s*(?P<min>\d{1,2}(?:\.\d+)?)\s*%)'
    r'[^~]*~[^~]*'
    r'(?:ceiling_rate_value\s*(?P<max>\d{1,2}(?:\.\d+)?)\s*%)', re.I | re.S)

## 변동금리
RE_ADAPTIVE_RANGE = re.compile(
    r'adaptive_rate_scheme\s*:\s*(?:floor_rate_value\s*(?P<min>\d{1,2}(?:\.\d+)?)\s*%)'
    r'[^~]*~[^~]*'
    r'(?:ceiling_rate_value\s*(?P<max>\d{1,2}(?:\.\d+)?)\s*%)', re.I | re.S)

## LTV 정규식
RE_LTV = re.compile(r'(LTV|담보인정비율|최대\s*적용\s*가능\s*LTV)[^0-9]{0,15}(?P<ltv>\d{1,3})\s*%(\s*(?!p))?', re.I)

## 제출 서류
RE_DOCS = re.compile(
    r'(필요서류|제출서류|관련서류|대출준비서류|선택서류)\s*[:\s]*(.*?)(?:\n\n|\n\s*(?:필요서류|제출서류|관련서류|대출준비서류|선택서류)|$)',
    re.I | re.S
)

def _ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    """필수 컬럼 확인 및 타입 조정"""
    RATE_COLS = ["locked_min", "locked_max", "adaptive_min", "adaptive_max", "max_ltv"]
    for col in REQUIRED_COLS:
        if col not in df.columns:
            df[col] = df.get(col, "" if col not in RATE_COLS else float("nan"))
    for col in RATE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _clean_rate(v: Optional[float]) -> Optional[float]:
    """금리 유효성 검사 및 정제"""
    if v is None: return None
    if v < 0.5 or v > 30: return None
    return v


def extract_fixed_variable_rates_and_ltv(text: str) -> Tuple[
    Optional[float], Optional[float], Optional[float], Optional[float], Optional[float]]:
    """
    텍스트에서 고정금리 범위, 변동금리 범위, LTV 값을 추출
    (locked_min, locked_max, adaptive_min, adaptive_max, ltv)
    """

    locked_min = locked_max = adaptive_min = adaptive_max = ltv = None
    if not text:
        return locked_min, locked_max, adaptive_min, adaptive_max, ltv

    t = re.sub(r'\s+', ' ', text)

    ## 고정금리
    m = RE_LOCKED_RANGE.search(t)
    if m:
        locked_min = _clean_rate(float(m.group('min')))
        locked_max = _clean_rate(float(m.group('max')))
        if locked_min is not None and locked_max is not None and locked_min > locked_max:
            locked_min, locked_max = locked_max, locked_min

    ## 변동금리
    m = RE_ADAPTIVE_RANGE.search(t)
    if m:
        adaptive_min = _clean_rate(float(m.group('min')))
        adaptive_max = _clean_rate(float(m.group('max')))
        if adaptive_min is not None and adaptive_max is not None and adaptive_min > adaptive_max:
            adaptive_min, adaptive_max = adaptive_max, adaptive_min

    ## LTV 추출
    ml = RE_LTV.search(t)
    if ml:
        try:
            ltv = float(ml.group('ltv'))
            if ltv is not None and (ltv < 10 or ltv > 100): ltv = None
        except Exception:
            ltv = None

    return locked_min, locked_max, adaptive_min, adaptive_max, ltv


def fetch_rows(conn: sqlite3.Connection, table: str) -> Dict[str, Any]:
    """DB 테이블에서 모든 행을 가져와 raw_text를 만듦"""
    cur = conn.cursor()
    cur.execute(f"SELECT rowid, data_value FROM \"{table}\"")
    full_text = [str(row[1]) for row in cur.fetchall()]
    # table_name = table.replace('_data', '').strip()
    table_name = table.replace('_data', '').replace('_terms', '').strip()
    return {
        "bank_name": None,
        "source_table": table_name,
        "raw_text": "\n".join(full_text),
        "term_years": None,
    }

def fetch_all_products(conn: sqlite3.Connection):
    """DB의 모든 테이블에서 데이터를 추출하여 상품 리스트를 만듦"""
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [tbl[0] for tbl in cur.fetchall()]

    all_products = []
    for table_name in tables:
        if table_name.lower() == 'sqlite_sequence': continue
        try:
            product_data = fetch_rows(conn, table_name)
            all_products.append(product_data)
        except Exception:
            continue
    return all_products


def guess_bank_and_product(bank_name: str, source_table: str):
    """
    테이블 이름에서 은행명과 상품명을 유추
    """
    src = (source_table or "").strip()
    parts = src.split('_', 1)
    bank, product = (parts[0].strip(), parts[1].strip()) if len(parts) == 2 else (src.strip(), "약관")
    bank = re.sub(r'(은행|저축은행|주식회사)$', '', bank).strip()
    product = product.replace("상품설명서", "").replace("상품약관", "").strip()
    return bank or "미상", product or "약관"


def build_df_from_sqlite(db_path: str) -> pd.DataFrame:
    """SQLite DB에서 데이터를 추출, 가공하여 DataFrame을 직접 반환"""
    if not os.path.exists(db_path):
        # DB가 없는 경우 추천 시스템에서 더미 데이터로 대체할 수 있도록 에러 발생 대신 빈 DataFrame 반환
        return pd.DataFrame(columns=REQUIRED_COLS)

    conn = sqlite3.connect(db_path)

    try:
        products_data = fetch_all_products(conn)
    finally:
        conn.close()

    if not products_data:
        return pd.DataFrame(columns=REQUIRED_COLS)

    out = []

    for r in products_data:
        bank, product = guess_bank_and_product(r.get("bank_name"), r.get("source_table"))
        raw_text = r.get("raw_text") or ""

        locked_min, locked_max, adaptive_min, adaptive_max, ltv = extract_fixed_variable_rates_and_ltv(raw_text)
        doc_text = raw_text.strip()
        documents_required = extract_document_info(doc_text)

        out.append({
            "bank": bank,
            "product": product,
            "locked_min": locked_min,
            "locked_max": locked_max,
            "adaptive_min": adaptive_min,
            "adaptive_max": adaptive_max,
            "max_ltv": ltv,
            "doc_path": f"db://{r.get('source_table')}/{bank}_{product}",
            "doc_text": doc_text[:8000],
            "documents_required": documents_required
        })

    df = pd.DataFrame(out)
    df = _ensure_columns(df)
    return df


def _fmt_rate(r: pd.Series, user_pref: Literal["고정", "변동"]) -> str:
    """사용자 선호에 따라 고정/변동 금리 정보 """
    prefix = "locked" if user_pref == "고정" else "adaptive"
    rmin = r.get(f"final_rate_min") if r.get(f"final_rate_min") is not None else r.get(f"{prefix}_min")
    rmax = r.get(f"final_rate_max") if r.get(f"final_rate_max") is not None else r.get(f"{prefix}_max")

    if pd.notna(rmin) and pd.notna(rmax): return f"{rmin:.2f}%~{rmax:.2f}%"
    if pd.notna(rmin): return f"{rmin:.2f}%"
    if pd.notna(rmax): return f"{rmax:.2f}%"
    return f"자료상 {user_pref}금리 미기재"


def _safe_parse_json(s: str) -> dict:
    """JSON 문자열을 안전하게 파싱"""
    s = s.strip()
    s = re.sub(r'^```(?:json)?', '', s, flags=re.I).strip()
    s = re.sub(r'```$', '', s, flags=re.I).strip()
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r'\{.*\}', s, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return {}
        return {}


def extract_document_info(text: str) -> str:
    """상품 텍스트에서 제출 서류 관련 정보를 추출"""
    if not text:
        return "제출 서류 정보 없음."

    # 줄 바꿈 통일
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    extracted_info = []

    # 모든 일치 항목을 찾기
    matches = RE_DOCS.findall(text)

    for keyword, content in matches:
        content_clean = content.strip()

        # 최대 500자로 출력
        if len(content_clean) > 500:
            content_clean = content_clean[:500] + "..."
        if content_clean:
            # 추출된 정보를 '키워드: 내용' 형식으로 저장
            extracted_info.append(f"**{keyword}**: {content_clean}")

    if extracted_info:
        return "\n".join(extracted_info)
    else:
        return "제출 서류 정보 없음."

##############################################################################################################
# --- 상품 추천 시스템 메인 로직 ---
##############################################################################################################

EXPLAIN_PROMPT = """

너는 한국의 은행 주택담보대출 전문 상담 직원이며, 대출 상품을 과도하게 권유하지 않고 사용자의 입력 정보와 수치 데이터를 기반으로 차분하고 신뢰감 있는 설명을 제공해야 한다.
사용자의 상황에 맞춰 해당 상품을 추천하는 이유를 한국어로 정확히 3문장으로 작성하되, 각 문장은 100자 이내, 전체는 300자 이내로 제한한다.
1문장에서는 상품이 사용자의 조건과 목적에 어떻게 부합하는지 핵심을 요약하고,
2문장에서는 금리·최대 대출 가능액·월 상환액·DSR·LTV·규제지역 여부 등 제공된 수치와 정책 기준을 근거로 장점을 설명하며
가능하면 “이 상품은 규제지역 기준 LTV 40%가 적용되어 최대 ○○억까지 가능하여…”처럼 자연스럽게 포함한다.
3문장에서는 상환 부담 변화나 금리 변동 가능성 등 사용자가 알아야 할 주의사항을 간단히 언급하고,
3문장을 말한 뒤에는 절대 추가 설명을 하지 않으며 마지막 문장은 반드시 마침표로 끝낸다.
모든 설명은 제공된 수치와 약관 정보만을 근거로 하며, 추측·과장·정책 확정 표현·과도한 영업 멘트는 절대 포함하지 않는다.
반드시 유효한 JSON 형식으로만 응답하세요.

[사용자]{user_json}
[후보]
{top_rows}

출력 형식:
{{"recommendations":[
    {{"bank":"OO","product":"...", "rate_range":"3.5%~4.8%","why":"..."}},
    ...
]}}

"""

#####################################################################

def rule_filter(df: pd.DataFrame, u: UserInput, rc: List[ReasoningStep]) -> pd.DataFrame:
    """
    요청된 LTV, DSR, 상품별 조건(나이/고용/담보/생애최초)을 적용하여 하드 필터링합니다.
    UserInput -> "annual_income, desired_loan_amount, loan_term_years, is_first_homebuyer"
    """
    if df.empty:
        rc.append(ReasoningStep(step="1차 필터", detail="데이터프레임이 비어 있어 필터링을 건너뜜니다."))
        return df.copy()

    # DSR 한도 계산 (평균 5% 금리, 40% DSR 기준 가정)
    # DSR 필터링을 위한 최대 가능 대출 금액
    rate_for_dsr_check = 0.05
    dsr_current, max_loan_dsr = compute_dsr_eligibility(
        annual_income=u.annual_income,
        desired_loan=u.desired_loan_amount,
        rate=rate_for_dsr_check,
        term_years=u.loan_term_years,
        dsr_limit=0.4
    )
    out = df.copy()

    # LTV 정책 한도 계산 (LTV 한도와 법정 최대한도 중 작은 값)
    max_loan_ltv_cap, ltv_reason, policy_ltv_rate = compute_policy_ltv_and_reason(u)

    # --- LTV 정책 한도 필터 (대출 금액 기준) ---
    # 원하는 대출 금액이 정책 LTV/CAP 한도를 초과하는 경우, 모든 상품 추천 불가
    if u.desired_loan_amount > max_loan_ltv_cap:
        reason = (
            f"고객님이 원하는 대출금액({u.desired_loan_amount:,.0f}원)이 정책 LTV/CAP 한도인 "
            f"({max_loan_ltv_cap:,.0f}원)를 초과하여 모든 상품 후보에서 제외됩니다."
        )
        out = out.iloc[0:0]
    else:
        reason = f"고객님이 원하는 대출금액이 정책 LTV/CAP 한도를 충족하여 상품을 유지합니다."

    rc.append(ReasoningStep(step="정책 LTV 필터", detail=reason))
    if out.empty:
        return out
    #####################################################################

    # --- 상품별 최대 LTV 한도 필터 ---
    ltv_max_prod = pd.to_numeric(out["max_ltv"], errors='coerce').fillna(100)  # LTV 정보 없으면 100%로 간주 (통과)
    product_max_loan_by_ltv = ltv_max_prod * u.house_price / 100.0

    # 원하는 대출 금액이 상품의 LTV 기준 최대 대출 금액을 초과하는 경우, 해당 상품을 제외
    mask_prod_ltv = (u.desired_loan_amount <= product_max_loan_by_ltv)
    out = out[mask_prod_ltv]

    rc.append(ReasoningStep(step="상품 LTV 필터", detail=f"상품 LTV 기준 한도 초과 상품 제외 후, → {len(out)}건 유지"))
    if out.empty:
        return out
    #####################################################################

    # --- DSR 한도 필터 ---
    # 대출 금액 기준으로 계산된 DSR이 정책 한도(0.4)를 초과하는 경우, 모든 상품을 제외
    # DTI는 DSR에 포함되거나 별도 부채 정보가 필요하므로 DSR 필터만 적용
    if u.desired_loan_amount > max_loan_dsr:
        reason_dsr = (
            f"DSR 한도 기준 고객님의 최대 대출 가능액은 {max_loan_dsr:,.0f}원입니다."
            f" 따라서 고객님이 원하는 대출금액인 {u.desired_loan_amount:,.0f}원은 이를 초과하므로 모든 상품이 제외됩니다."
        )


        out = out.iloc[0:0]
    else:
        reason_dsr = f"고객님이 원하는 대출금액이 DSR 한도를 충족하여 상품을 유지합니다."

    rc.append(ReasoningStep(step="고객 데이터 맞춤 DSR 필터", detail=reason_dsr))
    if out.empty:
        return out

    return out.copy()
##############################################################################################################
## 추가 확인 필요###--------------------------------------------------------------------------------------------------------------
##############################################################################################################
def score_rule(product: pd.Series, user: UserInput, loan_amount: float) -> float:
    """
    요청된 4가지 기준으로 상품에 점수를 부여합니다.
    """
    score = 0.0

    # 1) 금리 점수 (낮을수록 점수↑, 50% 가중치)
    user_pref = user.fixed_or_variable_pref
    prefix = "locked" if user_pref == "고정" else "adaptive"

    # 선호 금리 사용 시도
    rmin = product.get(f"{prefix}_min")
    rmax = product.get(f"{prefix}_max")

    # 선호 금리가 없으면, 다른 쪽 금리를 대체로 사용
    if pd.isna(rmin) and pd.isna(rmax):
        other_prefix = "adaptive" if user_pref == "고정" else "locked"
        rmin = product.get(f"{other_prefix}_min")
        rmax = product.get(f"{other_prefix}_max")

    rmin = rmin if pd.notna(rmin) else 5.0
    rmax = rmax if pd.notna(rmax) else 5.0

    avg_rate = (rmin + rmax) / 2
    rate_score = max(0, 100 - avg_rate * 10)
    score += rate_score * 0.5  # 50% 가중치

    # 2) 대출 한도 점수 (원하는 금액 대비 여유가 있는지, 20% 가중치)
    ltv_max_prod = product.get("max_ltv") if pd.notna(product.get("max_ltv")) and product.get("max_ltv") > 0 else 100
    max_loan_by_ltv = ltv_max_prod * user.house_price / 100.0

    limit_ratio = max_loan_by_ltv / loan_amount
    if limit_ratio < 1:
        limit_score = 0
    else:
        limit_score = min(100, (limit_ratio - 1) * 200)
    score += limit_score * 0.2  # 20% 가중치

    # 3) 선호 금리 유형 (고정/변동) 적합도 (15% 가중치)
    # 선호하는 금리 유형의 데이터가 존재하는지 확인
    user_pref_prefix = "locked" if user.fixed_or_variable_pref == "고정" else "adaptive"

    if pd.notna(product.get(f"{user_pref_prefix}_min")) or pd.notna(product.get(f"{user_pref_prefix}_max")):
        pref_score = 100  # 선호하는 금리 데이터가 있으면 100점
    else:
        # 선호하지 않는 금리 유형의 데이터라도 있다면 50점 (차선책 존재)
        other_pref_prefix = "adaptive" if user_pref_prefix == "locked" else "locked"
        if pd.notna(product.get(f"{other_pref_prefix}_min")) or pd.notna(product.get(f"{other_pref_prefix}_max")):
            pref_score = 50
        else:
            pref_score = 0
    score += pref_score * 0.15  # 15% 가중치

    # 4) 상환기간 적합도 (15% 가중치)
    min_p = product.get("min_period") if pd.notna(product.get("min_period")) else 10
    max_p = product.get("max_period") if pd.notna(product.get("max_period")) else 40
    user_period = user.loan_term_years

    if min_p <= user_period <= max_p:
        period_score = 100
    else:
        period_score = 0
    score += period_score * 0.15  # 15% 가중치

    return score


def score_products(df: pd.DataFrame, u: UserInput, rc: List[ReasoningStep]) -> pd.DataFrame:
    """필터링된 상품에 스코어를 매기고, 예상 지표를 추가합니다."""
    if df.empty: return df

    max_loan_ltv_cap, ltv_reason, policy_ltv = compute_policy_ltv_and_reason(u)
    rc.append(ReasoningStep(step="정책 LTV 한도", detail=ltv_reason))

    rate_for_strict_dsr_check = 0.05
    _, max_loan_dsr_strict = compute_dsr_eligibility(
        annual_income=u.annual_income,
        desired_loan=1.0,
        rate=rate_for_strict_dsr_check,
        term_years=u.loan_term_years,
        dsr_limit=0.4
    )
    rc.append(ReasoningStep(step="정책 DSR 한도",
                            detail=f"스코어링을 위한 DSR 40% 기준 최대 가능액: {max_loan_dsr_strict:,.0f}원"))

    out = df.copy()

    def apply_metrics_and_score(r):
        # 금리 값 결정 로직: 사용자 선호에 따라 금리 추출
        user_pref = u.fixed_or_variable_pref
        prefix = "locked" if user_pref == "고정" else "adaptive"

        # 선호 금리 사용 시도
        rmin = r.get(f"{prefix}_min")
        rmax = r.get(f"{prefix}_max")

        # 선호 금리가 없으면, 다른 금리 사용 (계산은 해야 하므로)
        if pd.isna(rmin) and pd.isna(rmax):
            other_prefix = "adaptive" if user_pref == "고정" else "locked"
            rmin = r.get(f"{other_prefix}_min")
            rmax = r.get(f"{other_prefix}_max")

        # 둘 다 없으면 기본값 5.0%
        rmin = rmin if pd.notna(rmin) else 5.0
        rmax = rmax if pd.notna(rmax) else 5.0
        rate_for_calc = (rmin + rmax) / 2.0
        # --- [수정 끝] ---

        ltv_max_prod = r.get("max_ltv")

        # DSR 계산 (은행권 DSR 40% 적용)
        dsr_limit = 0.4
        dsr, _ = compute_dsr_eligibility(
            annual_income=u.annual_income,
            desired_loan=u.desired_loan_amount,
            rate=rate_for_calc / 100.0,
            term_years=u.loan_term_years,
            dsr_limit=dsr_limit
        )

        # 상품 자체 LTV 기준 최대 대출액
        max_loan_product = u.house_price * (ltv_max_prod / 100.0) if pd.notna(
            ltv_max_prod) and ltv_max_prod > 0 else float('inf')

        # 최종 Max Loan 결정: 정책/법정 LTV Cap, 엄격한 정책 DSR 한도(5.0% 기준), 상품 자체 LTV 한도 중 최소값
        max_possible_loan = min(max_loan_ltv_cap, max_loan_dsr_strict, max_loan_product)

        s = score_rule(r, u, u.desired_loan_amount)

        return pd.Series({
            "score": round(s, 2),
            "final_rate_min": rmin,  # 최종 계산에 사용된 Min 금리
            "final_rate_max": rmax,  # 최종 계산에 사용된 Max 금리
            "rate_for_calc": rate_for_calc,
            "estimated_monthly_payment": calc_monthly_payment(u.desired_loan_amount, rate_for_calc / 100.0,
                                                              u.loan_term_years),
            "estimated_dsr": round(dsr, 3),
            "max_possible_loan": max_possible_loan,
        })

    metrics_df = out.apply(apply_metrics_and_score, axis=1)
    out = pd.concat([out, metrics_df], axis=1)

    out = out.sort_values("score", ascending=False)
    rc.append(ReasoningStep(step="스코어링",
                            detail=f"요청된 4가지 기준(금리, 한도, 선호유형, 기간)을 종합하여 → {len(out)}건에 점수 부여"))
    return out


def llm_explain_and_finalize(u: UserInput, top_df: pd.DataFrame, rc: List[ReasoningStep]) -> List[RecItem]:
    """LLM을 사용하여 최종 추천 항목과 그 이유를 생성하고, RAG 근거를 붙입니다."""
    if top_df.empty: return []
    head = top_df.head(5).copy()

    # _fmt_rate에 사용자 선호 금리 유형 전달
    head['rate_range_fmt'] = head.apply(lambda r: _fmt_rate(r, u.fixed_or_variable_pref), axis=1)

    top_rows_for_llm = head[[
        "bank", "product", "rate_range_fmt", "estimated_dsr", "max_possible_loan", "score"
    ]].rename(columns={'rate_range_fmt': 'rate_range'}).to_dict(orient="records")

    outs: List[RecItem] = []

    try:
        user_json = u.model_dump_json(indent=None, exclude_none=True)

        completion = openai.chat.completions.create(
            # NOTE: DummyOpenAI 사용 시 실제 API 호출은 일어나지 않습니다.
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": EXPLAIN_PROMPT},
                # FIX: SyntaxError 방지를 위해 딕셔너리 구문을 {"role": "user", ...}로 명확히 수정
                {"role": "user", "content": f"[사용자]{user_json}\n[후보]{json.dumps(top_rows_for_llm, ensure_ascii=False)}"}
            ],
            temperature=0.2,
            response_format={"type": "json_object"}
        )
        res = completion.choices[0].message.content
        data = _safe_parse_json(res)

        for item in data.get("recommendations", [])[:3]:
            try:
                # LLM 결과 파싱
                llm_rec = RecItemLLM(**item)

                # 데이터프레임에서 계산 지표 매칭
                match = head[(head['bank'] == llm_rec.bank) & (head['product'] == llm_rec.product)]
                if not match.empty:
                    match_row = match.iloc[0]
                    outs.append(RecItem(
                        bank=llm_rec.bank, product=llm_rec.product, term_years=u.loan_term_years,
                        # 최종 계산에 사용된 금리 값을 저장
                        rate_min=match_row['final_rate_min'],
                        rate_max=match_row['final_rate_max'],
                        # --- [수정 끝] ---
                        rate_range=llm_rec.rate_range,
                        estimated_monthly_payment=match_row['estimated_monthly_payment'],
                        estimated_dsr=match_row['estimated_dsr'],
                        max_possible_loan=match_row['max_possible_loan'],
                        score=match_row['score'],
                        why=llm_rec.why,  # <--- LLM이 생성한 'why' 사용
                        documents_required=match_row['documents_required']
                    ))
            except Exception as parse_e:
                pass

    except Exception as e:
        pass

    # Fallback fill (LLM 호출 또는 파싱 실패 시: 상세한 규칙 기반 설명 사용)
    if len(outs) < 3:
        for _, r in head.iterrows():
            if len(outs) >= 3: break
            if any(o.product == r["product"] and o.bank == r["bank"] for o in outs): continue

            # 규칙 기반 'why' 문구 생성: 합리적인 설명을 제공하여 사용자의 신뢰도를 높입니다.
            rate_range_fmt = _fmt_rate(r, u.fixed_or_variable_pref)

            why_text = (
                f"이 상품은 고객님이 선호하시는 **{u.fixed_or_variable_pref}** 금리 유형을 제공합니다. "
                f"최저 금리는 **{r['final_rate_min']:.2f}%**({rate_range_fmt})로 금리 경쟁력이 우수하며, "
                f"최대 대출 가능 한도 **{r['max_possible_loan']:,.0f}원**으로 희망액({u.desired_loan_amount:,.0f}원) 확보에 유리합니다. "
                f"산정된 DSR은 **{r['estimated_dsr']:.3f}** 수준으로, 월 상환액({r['estimated_monthly_payment']:,.0f}원) 대비 상환 부담이 낮습니다."
            )

            outs.append(RecItem(
                bank=r["bank"], product=r["product"], term_years=u.loan_term_years,
                rate_min=r['final_rate_min'],
                rate_max=r['final_rate_max'],
                rate_range=rate_range_fmt,
                estimated_monthly_payment=r['estimated_monthly_payment'],
                estimated_dsr=r['estimated_dsr'], max_possible_loan=r['max_possible_loan'],
                score=r['score'],
                why=why_text,  # <-- 상세한 규칙 기반 설명 사용

                documents_required=r['documents_required']
            ))

    # RAG 근거 추가 (수정된 retrieve_terms_for_product 함수 사용)
    for r in outs[:3]:
        # 'head' DataFrame에서 해당 상품의 row를 찾습니다.
        product_row = head[(head['bank'] == r.bank) & (head['product'] == r.product)]
        if not product_row.empty:
            evidence_text = retrieve_terms_for_product(product_row.iloc[0])
            evidence_list = [e.strip() for e in evidence_text.split('\n\n') if e.strip()]
            r.evidence = evidence_list
        else:
            r.evidence = ["상품 데이터 추출 실패."]

    return outs[:3]


def recommend_loans(df: pd.DataFrame, user: UserInput) -> RecOutput:
    """전체 대출 추천 프로세스를 실행합니다."""
    rc: List[ReasoningStep] = []

    cand = rule_filter(df, user, rc)
    scored = score_products(cand, user, rc)

    recs = llm_explain_and_finalize(user, scored, rc)

    rc.append(ReasoningStep(step="완료", detail=f" 총 {len(recs)}개 추천"))

    return RecOutput(
        user=user,
        recommendations=recs,
        reasoning_chain=rc,
    )


##############################################################################################################
# --- 5. 메인 실행 함수 (수정 없음) ---
##############################################################################################################

def run_recommender(user_input_dict: dict):
    """프론트엔드 API용 함수."""
    load_policy_corpus_from_db()

    try:
        df_products = build_df_from_sqlite(PRODUCT_DB_PATH)
    except FileNotFoundError:
        df_products = pd.DataFrame(columns=REQUIRED_COLS)

    # 1) 새로운 입력 딕셔너리를 파싱하여 UserInput 모델로 변환 (Validation 적용)

    # 입력 파라미터 파싱 및 변환
    term_years = _parse_term_years(str(user_input_dict.get('loan_term_years', '20년')))
    annual_income_val = _parse_annual_income(str(user_input_dict.get('annual_income', '0')))
    # houses_owned_val: '무주택' -> 0, '1주택' -> 1
    houses_owned_str = str(user_input_dict.get('house_owned', '무주택'))
    houses_owned_val = 0 if houses_owned_str.startswith('무') else (
        int(re.search(r'\d+', houses_owned_str).group(0)) if re.search(r'\d+', houses_owned_str) else 1)
    is_first_homebuyer_val = str(user_input_dict.get('is_first_homebuyer', '아니오')).startswith('예')
    # 금리 유형 선호도 파싱
    fixed_or_variable_pref_str = str(user_input_dict.get('fixed_or_variable_pref', '고정'))
    fixed_or_variable_pref_val: Literal["고정", "변동"] = "고정" if "고정" in fixed_or_variable_pref_str else "변동"

    # [추가]: 파싱된 핵심 입력 값을 출력하는 로직 추가
    # print("--- 1. 시스템 내부 파싱 결과 (UserInput 객체 생성 전) ---")
    print(f"  - 대출 기간(년): {term_years}")
    print(f"  - 연소득(원): {annual_income_val:,.0f}")
    print(f"  - 주택 보유 수: {houses_owned_val} 주택")
    print(f"  - 생애최초 여부(bool): {'True' if is_first_homebuyer_val else 'False'}")
    print(f"  - 선호 금리 유형: {fixed_or_variable_pref_val}")
    print("-" * 55)
    # [추가 끝]

    # UserInput 모델 생성 (내부 로직 유지를 위한 default 값 사용)
    user = UserInput(
        house_price=float(user_input_dict.get("house_price", 0)),
        desired_loan_amount=float(user_input_dict.get("desired_loan_amount", 0)),
        loan_term_years=term_years,
        annual_income=annual_income_val,
        houses_owned=houses_owned_val,
        is_first_homebuyer=is_first_homebuyer_val,
        property_type=user_input_dict.get("property_type", "아파트"),
        house_address=user_input_dict.get("house_address", "서울시 강남구"),
        fixed_or_variable_pref=fixed_or_variable_pref_val,  # 값 전달
        # purpose, employment_type, credit_tier는 UserInput 모델의 default 값 사용
    )

    # 2) 추천 로직 실행
    result = recommend_loans(df_products, user)

    # 3) Pydantic V2 model_dump() 사용
    return result.model_dump(exclude_none=True)


##############################################################################################################

chat_llm = ChatOpenAI(model_name="gpt-4o-mini",
                      temperature=0)


# 최근 대화가 max_token_limit을 초과할 경우에 요약하여 저장
memory = ConversationSummaryBufferMemory(
    llm = chat_llm, # 대화를 요약하며 메모리 저장하기 위한 기능의 llm 설정
    max_token_limit = 7000, # 최근대화 토큰 수가 80을 넘어가면 요약
    memory_key = 'chat_history', # 메모리에 "chat_history"라는 키로 대화를 저장, Default 값은 history
    return_messages = True #  True로 설정 시 messages의 리스트형태로 histroy 항목을 반환, False로 설정 시 string으로 반환, Default 값은 False
)

def load_memory(input):
    print( input )
    return memory.load_memory_variables({})['chat_history'] # 메모리에 "chat_history"라는 키로 저장된 대화기록 반환

system_prompt = (
        "당신은 주택담보대출 상품 추천 및 상담 전문가입니다. "
        "사용자의 질문에 응답할 때, 도구(run_recommender)를 호출할지 결정합니다. "
        "도구 호출에 필요한 모든 정보가 있을 때만 도구를 호출해야 합니다. "
        "만약 이전에 추천 결과가 메모리에 있다면, 도구를 다시 호출하지 않고 메모리 내용을 참조하여 답변하세요."
    )

prompt = ChatPromptTemplate.from_messages(
    [
        ('system', system_prompt),
        MessagesPlaceholder(variable_name='chat_history'),
        ('human','{question}')
    ]
)


def invoke_chain(question: Optional[str] = None, tool_output: Optional[List[Dict[str, Any]]] = None):
    """
    도구 호출 결과(tool_output)를 메모리에 저장하거나,
    질문(question)을 처리하고 결과를 메모리에 저장합니다.
    """

    # 1. tool_output 저장 로직 (질문 유무와 상관없이 실행 가능)
    if tool_output:
        # 핵심 정보 추출 및 저장 로직 (이전 답변의 2번 개선 사항 적용)
        summary_list = []
        for rec in tool_output:
            # LLM이 쉽게 참조할 수 있도록 핵심 정보만 추출
            summary_list.append({
                "은행": rec['bank'],
                "상품": rec['product'],
                "금리범위": rec.get('rate_range', '정보 없음'),
                "최대대출가능액": f"{rec['max_possible_loan']:,.0f}원",
                "추천이유": rec['why']
            })

        summary_json = json.dumps(summary_list, indent=2, ensure_ascii=False)

        # 메모리에 추천 결과를 AI 응답 형태로 저장 (LLM이 참고하도록 문맥 제공)
        # LLM에게 전달할 인풋 메시지(가상의 사용자 요청)
        input_message = '주택담보대출 추천해줘'
        # 메모리에 저장할 아웃풋 메시지(추천 결과)
        output_message = f"추천 상품 목록 (참조): {summary_json}"

        # 여기서 메모리에 저장합니다.
        memory.save_context(
            {'input': input_message},
            {'output': output_message}
        )

    # 2. 질문 처리 로직 (question이 있을 때만 실행)
    if question:
        # 이제, 기존 체인 호출 로직을 사용
        # load_memory를 통해 이미 tool_output 저장 내역이 chat_history에 포함됨
        result = chain.invoke({'question': question})

        # 마지막 질문과 응답을 저장
        memory.save_context(
            {'input': question},
            {'output': result.content}
        )
        return result

    # 질문이 없고 tool_output만 전달된 경우
    return None

chain = RunnablePassthrough.assign(chat_history=load_memory) | prompt |  chat_llm


##############################################################################################################

def main():
    """DB 추출부터 추천까지의 전체 프로세스를 실행합니다."""
    print("==================================================")

    # 1. 정책 코퍼스 로드
    load_policy_corpus_from_db()

    # 2. 상품 데이터 로드
    print(f"1. SQLite DB ({PRODUCT_DB_PATH})에서 상품 약관 추출 및 DataFrame 생성...")
    try:
        df_products = build_df_from_sqlite(PRODUCT_DB_PATH)
        print(f"[OK] DB에서 총 {len(df_products)}건 상품 추출 완료")
    except FileNotFoundError as e:
        pass
        # print(f"[ERROR] 상품 DB 로드 실패: {e}. 더미 데이터로 대체합니다.")
        # df_products = pd.DataFrame(columns=REQUIRED_COLS)

    print("--------------------------------------------------")

    # 3. 사용자 입력 (JSON 출력에 맞게 수정)
    new_user_input = {
        'house_address': '성남시 분당구',
        'property_type': '아파트',
        'house_price': 1_500_000_000,  ## 주택 가격
        'desired_loan_amount': 600_000_000,  ## 대출 희망 금액
        'annual_income': '5000',
        'loan_term_years': '30년',
        'house_owned': '무주택',  # 무주택 # 1주택
        'is_first_homebuyer': '예',  # 예 # 아니오
        'fixed_or_variable_pref': '변동',  # 고정 # 변동
    }

    # 사용자 입력 정리 및 출력
    print("2. 사용자 입력 데이터:")
    print(f"  - 주택 주소/유형: {new_user_input.get('house_address')}, {new_user_input.get('property_type')}")
    print(f"  - 주택 가격: {new_user_input.get('house_price', 0):,.0f}원")
    print(f"  - 희망 대출액: {new_user_input.get('desired_loan_amount', 0):,.0f}원")
    print(f"  - 연소득 정보: {new_user_input.get('annual_income')}")
    print(f"  - 대출 기간: {new_user_input.get('loan_term_years')}")
    print(f"  - 주택 소유 여부: {new_user_input.get('house_owned')}")
    print(f"  - 생애 최초 구매: {new_user_input.get('is_first_homebuyer')}")
    print(f"  - 선호 금리 유형: {new_user_input.get('fixed_or_variable_pref')}")
    print("--------------------------------------------------")

    # 4. 대출 추천 시스템 실행
    print(
        f"3. 대출 추천 시스템 실행 (주소: {new_user_input['house_address']}, 희망액:{new_user_input['desired_loan_amount']:,.0f}원)...")
    try:
        # run_recommender 함수 호출 시 정책/한도 계산 로직이 실행됨
        result_dict = run_recommender(new_user_input)
        recommendations = result_dict.get('recommendations', [])

        print("[OK] 추천 완료")
        print("--------------------------------------------------")
        print("4. 최종 추천 결과:")

        # 정책 한도 계산 결과 출력
        ltv_step = next((s for s in result_dict['reasoning_chain'] if s['step'] == '정책 LTV 한도'), None)
        if ltv_step:
            print(f"정책 LTV 한도 결정: {ltv_step['detail']}")

        # 정책 DSR 한도 계산 결과 출력 (새로 추가)
        dsr_step = next((s for s in result_dict['reasoning_chain'] if s['step'] == '정책 DSR 한도'), None)
        if dsr_step:
            print(f"정책 DSR 한도 결정: {dsr_step['detail']}")

        # 추천 상품의 최대 가능 대출 금액 출력
        for i, rec in enumerate(result_dict['recommendations']):
            print(f"[{i + 1}] {rec['bank']} {rec['product']} - 최대 가능 금액: {rec['max_possible_loan']:,.0f}원")

        # 전체 JSON 출력
        print("\n=== 전체 JSON 출력 ===")
        print(json.dumps(result_dict, indent=2, ensure_ascii=False))

    except Exception as e:
        print(f"[ERROR] 사용자 입력/추천 시스템 실행 실패: {e.__class__.__name__}: {e}")
        sys.exit(1)

    print("==================================================")

    # print("\n" + "=" * 80)
    # print("[시스템] 첫 질문 전에 추천 결과를 메모리에 저장 중...")
    # invoke_chain(tool_output=recommendations)
    # print("[시스템] 메모리 저장 완료.")
    # print(memory.load_memory_variables({}))  # 메모리 저장 내용 확인

    print("\n" + "=" * 80)
    # reponse = invoke_chain(
    #     question='방금 추천해준 상품 중 첫번째 상품의 금리 범위와 추천 이유는 뭐였지?'
    # )
    # reponse = invoke_chain(
    #     question='추천 상품이 없는 이유를 알려줘?'
    # )
    # print(reponse.content)
    # print(memory.load_memory_variables({}))

    # print("\n" + "=" * 80)
    # reponse = invoke_chain('방금 추천해준 상품 중 두번째 상품의 금리 범위와 추천 이유는 뭐였지?')
    # print(reponse.content)
    # print(memory.load_memory_variables({}))
    #
    # print("\n" + "=" * 80)
    # reponse = invoke_chain('방금 추천해준 상품 중 세번째 상품의 금리 범위와 추천 이유는 뭐였지?')
    # print(reponse.content)
    # print(memory.load_memory_variables({}))
    #
    # print("\n" + "=" * 80)
    # reponse = invoke_chain('조금전 이야기한 상품에 대한 차이를 비교해줘')
    # print(reponse.content)
    # print(memory.load_memory_variables({}))

if __name__ == "__main__":
    main()
