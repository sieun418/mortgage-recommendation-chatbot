from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
from functools import lru_cache
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, conint, confloat, conlist

from langchain.memory import ConversationSummaryBufferMemory
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

##############################################################################################################
# --- 0. 설정 ---
##############################################################################################################

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

PRODUCT_DB_PATH = os.path.join(os.getcwd(), "bank_product_terms.db")
POLICY_DB_PATH = os.path.join(os.getcwd(), "bank_policy_terms.db")

# 상품 DataFrame 필수 컬럼
REQUIRED_COLS = [
    "bank", "product",
    "locked_min", "locked_max",      # 고정금리 범위
    "adaptive_min", "adaptive_max",  # 변동금리 범위
    "max_ltv",                       # 상품 자체 최대 LTV(%)
    "doc_text",                      # 약관 원문 (RAG 근거용)
]

# 약관에서 금리를 찾지 못한 상품의 상환액·DSR 계산에만 쓰는 가정 금리(%).
# 화면에는 이 값을 실제 금리처럼 보여주지 않고 '미기재(가정)'로 표시합니다.
DEFAULT_RATE_PCT = 5.0

# 정책 코퍼스 (load_policy_corpus_from_db에서 채움)
POLICY_CHUNKS: List[str] = []


##############################################################################################################
# --- 1. 데이터 모델 ---
##############################################################################################################

class ReasoningStep(BaseModel):
    """추천 과정의 단계와 상세 내용을 기록하는 모델입니다."""
    step: str
    detail: str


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
    """LLM 출력을 위한 추천 항목 모델 (LLM이 생성할 필드)"""
    bank: str = Field(description="은행 이름")
    product: str = Field(description="상품 이름")
    rate_range: str = Field(description="예상 금리 범위 (예: 3.5%~4.8%)")
    why: str = Field(description="이 상품을 추천하는 1~2문장의 이유")


class RecItem(BaseModel):
    """최종 추천 항목 정보를 담는 모델입니다 (계산 지표 포함)."""
    bank: str
    product: str
    term_years: Optional[int]
    rate_min: Optional[float]  # 약관상 금리 (없으면 None)
    rate_max: Optional[float]
    rate_range: str            # 화면 표시용 금리 문자열
    estimated_monthly_payment: confloat(ge=0)
    estimated_dsr: confloat(ge=0)
    max_possible_loan: confloat(ge=0)
    score: confloat(ge=0)
    why: str
    documents_required: str = Field(description="상품 제출 서류 목록 요약")
    evidence: List[str] = Field(default_factory=list, description="RAG를 통해 검색된 근거 텍스트")


class RecOutput(BaseModel):
    """최종 추천 결과 전체를 담는 모델입니다."""
    user: UserInput
    reasoning_chain: conlist(ReasoningStep)
    recommendations: conlist(RecItem)


##############################################################################################################
# --- 2. 사용자 입력 파싱 ---
##############################################################################################################

def _parse_term_years(term_str: str) -> int:
    """대출 기간 문자열(예: '10년')에서 숫자만 추출합니다."""
    m = re.search(r'(\d+)', term_str)
    return int(m.group(1)) if m else 20


def _parse_korean_money_to_won(text: str) -> int:
    """
    '7,000', '1억', '1억 5,000', '3000만원' 등 한국식 금액(만원 단위)을
    원 단위(int)로 변환합니다.
    """
    text = text.replace(",", "").replace("만원", "").strip()

    match = re.match(r"(?:(\d+)억)?\s*(\d+)?", text)
    if not match:
        return 0

    eok, rest = match.group(1), match.group(2)
    total_manwon = 0
    if eok:
        total_manwon += int(eok) * 10000  # 1억 = 10,000만원
    if rest:
        total_manwon += int(rest)
    return total_manwon * 10000


def _parse_annual_income(income_str: str) -> int:
    """
    '3000만원 미만', '3000~5000', '7000~1억', '1억5000 이상'
    같은 문자열을 받아 원 단위(int)로 반환합니다.
    """
    income_str = income_str.strip().replace(" ", "")

    if income_str == "3000만원미만":
        return 3000 * 10000

    # 미만 → 상한의 50%
    if "미만" in income_str:
        return _parse_korean_money_to_won(income_str.replace("미만", "")) // 2

    # 이상 → 하한 그대로
    if "이상" in income_str:
        return _parse_korean_money_to_won(income_str.replace("이상", ""))

    # 범위 → 중간값
    if "~" in income_str:
        left, right = income_str.split("~")
        return (_parse_korean_money_to_won(left) + _parse_korean_money_to_won(right)) // 2

    return _parse_korean_money_to_won(income_str)


##############################################################################################################
# --- 3. 규제지역 · 차주 유형 · 정책 LTV ---
##############################################################################################################

# 규제지역 목록의 기준은 bank_policy_terms.db의 '부동산_규제지역_정리' 테이블입니다.
# 정책이 바뀌면 코드가 아니라 DB만 갱신하면 됩니다.
# 아래 목록은 DB를 읽지 못할 때만 쓰는 예비값이며, DB와 같은 내용(10.15 대책 기준)으로 맞춰 두었습니다.
_SEOUL_GU = [
    "강남구", "강동구", "강북구", "강서구", "관악구", "광진구", "구로구", "금천구", "노원구",
    "도봉구", "동대문구", "동작구", "마포구", "서대문구", "서초구", "성동구", "성북구", "송파구",
    "양천구", "영등포구", "용산구", "은평구", "종로구", "중구", "중랑구",
]
_GYEONGGI_REGULATED = [
    "과천시", "광명시", "성남시 분당구", "성남시 수정구", "성남시 중원구", "수원시 영통구",
    "수원시 팔달구", "수원시 장안구", "안양시 동안구", "용인시 수지구", "의왕시", "하남시",
]
_FALLBACK_REGION_TABLE: Dict[str, List[str]] = {
    "투기지역": ["서울시 강남구", "서울시 서초구", "서울시 송파구", "서울시 용산구"],
    "투기과열지구": [f"서울시 {g}" for g in _SEOUL_GU] + [f"경기 {g}" for g in _GYEONGGI_REGULATED],
    "조정대상지역": [f"서울시 {g}" for g in _SEOUL_GU] + [f"경기 {g}" for g in _GYEONGGI_REGULATED],
}

_PROVINCE_ALIASES = [
    ("서울특별시", "서울"), ("서울시", "서울"),
    ("경기도", "경기"),
    ("인천광역시", "인천"), ("인천시", "인천"),
    ("부산광역시", "부산"), ("부산시", "부산"),
    ("대구광역시", "대구"), ("대구시", "대구"),
    ("광주광역시", "광주"), ("대전광역시", "대전"), ("울산광역시", "울산"),
    ("세종특별자치시", "세종"), ("세종시", "세종"),
    ("강원특별자치도", "강원"), ("강원도", "강원"),
    ("충청북도", "충북"), ("충청남도", "충남"),
    ("전북특별자치도", "전북"), ("전라북도", "전북"), ("전라남도", "전남"),
    ("경상북도", "경북"), ("경상남도", "경남"),
    ("제주특별자치도", "제주"), ("제주도", "제주"),
]
_PROVINCES = (
    "서울", "경기", "인천", "부산", "대구", "광주", "대전", "울산", "세종",
    "강원", "충북", "충남", "전북", "전남", "경북", "경남", "제주",
)


def _normalize_address(address: str) -> str:
    """'서울특별시 마포구', '서울시 마포구', '서울 마포구'를 모두 '서울마포구'로 맞춥니다."""
    s = re.sub(r"\s+", "", address or "")
    for long_name, short_name in _PROVINCE_ALIASES:
        if s.startswith(long_name):
            return short_name + s[len(long_name):]
    return s


def _address_in_region(addr_n: str, entry_n: str) -> bool:
    """정규화된 주소가 규제지역 항목(예: '경기성남시분당구')에 속하는지 판단합니다."""
    if addr_n.startswith(entry_n):
        return True
    # 주소에 시·도가 빠진 경우('성남시 분당구', '과천시'): '시' 단위 항목만 시·도 없이 비교합니다.
    # '중구', '강서구'처럼 여러 시에 있는 구 이름은 시·도 없이는 판단할 수 없으므로 매칭하지 않습니다.
    if not addr_n.startswith(_PROVINCES):
        rest = entry_n[2:] if entry_n.startswith(_PROVINCES) else entry_n
        if "시" in rest and addr_n.startswith(rest):
            return True
    return False


@lru_cache(maxsize=1)
def _load_region_table() -> Dict[str, List[str]]:
    """정책 DB에서 규제지역 목록을 읽어 {구분: [정규화된 지역명]} 형태로 반환합니다."""
    table: Dict[str, List[str]] = {}
    if os.path.exists(POLICY_DB_PATH):  # sqlite3.connect는 파일이 없으면 빈 DB를 새로 만들어 버리므로 먼저 확인
        try:
            conn = sqlite3.connect(POLICY_DB_PATH)
            try:
                rows = conn.execute(
                    'SELECT data_value FROM "부동산_규제지역_정리" ORDER BY rowid'
                ).fetchall()
            finally:
                conn.close()
            section = None
            for (value,) in rows:
                value = str(value or "").strip()
                header = re.fullmatch(r"\[(.+)\]", value)
                if header:
                    section = header.group(1).strip()
                    table.setdefault(section, [])
                elif section and value:
                    table[section].append(_normalize_address(value))
        except Exception as e:
            print(f"[WARN] 규제지역 DB 로드 실패, 예비 목록 사용: {e}")
            table = {}

    if not any(table.get(k) for k in ("투기과열지구", "조정대상지역")):
        table = {k: [_normalize_address(x) for x in v] for k, v in _FALLBACK_REGION_TABLE.items()}
    return table


def _get_region_grade(address: str) -> Literal["투기과열지구", "조정대상지역", "비규제지역"]:
    """주소 기반 가장 강한 규제 지역 등급을 반환합니다. (기준: 정책 DB '부동산_규제지역_정리')"""
    addr_n = _normalize_address(address)
    table = _load_region_table()

    # 강한 규제 순서로 확인. 투기지역은 대출 규제상 투기과열지구와 같게 취급합니다.
    for section, grade in (("투기지역", "투기과열지구"),
                           ("투기과열지구", "투기과열지구"),
                           ("조정대상지역", "조정대상지역")):
        if any(_address_in_region(addr_n, entry) for entry in table.get(section, [])):
            return grade
    return "비규제지역"


def _determine_borrower_type(user: UserInput) -> Literal["생애최초", "서민실수요자", "일반차주"]:
    """사용자 정보 기반 차주 유형을 결정합니다."""
    # 생애최초: 무주택 + 세대 구성원 모두 과거 주택 소유 이력 없음
    if user.is_first_homebuyer and user.houses_owned == 0:
        return "생애최초"

    # 서민·실수요자: 부부합산 연소득 9천만원 이하 & 주택가격 8억원 이하 & 무주택세대주
    if (user.annual_income <= 90_000_000 and
            user.house_price <= 800_000_000 and
            user.houses_owned == 0):
        return "서민실수요자"

    # 일반차주 (무주택자 또는 처분조건부 1주택자)
    return "일반차주"


# 정책 LTV (기준: bank_policy_terms.db '대상별_한도_정리')
# 규제지역: 차주 유형별 LTV를 적용합니다.
REGULATED_LTV_BY_BORROWER = {"생애최초": 0.70, "서민실수요자": 0.60, "일반차주": 0.40}
# 비규제지역: 기본 70%. 우대 대상 차주가 일반차주보다 불리해지지 않도록 차주 유형별 값과 비교해 큰 값을 씁니다.
NON_REGULATED_BASE_LTV = 0.70


def compute_policy_ltv_and_reason(user: UserInput) -> Tuple[float, str, float]:
    """정책 LTV와 법정 최대한도를 적용한 대출 한도, 설명 문구, 적용 LTV 비율을 반환합니다."""
    borrower_type = _determine_borrower_type(user)
    region_grade = _get_region_grade(user.house_address)
    # 지역을 먼저 판단한 뒤 그 안에서 차주 유형을 적용합니다.
    if region_grade == "비규제지역":
        base_ltv_rate = max(NON_REGULATED_BASE_LTV, REGULATED_LTV_BY_BORROWER[borrower_type])
    else:
        base_ltv_rate = REGULATED_LTV_BY_BORROWER[borrower_type]
    ltv_limit = user.house_price * base_ltv_rate

    # 규제지역 주택가격 구간별 대출 최대한도
    statutory_max = 9_999_999_999
    if region_grade != "비규제지역":
        if user.house_price <= 1_500_000_000:
            statutory_max = 600_000_000
        elif user.house_price <= 2_500_000_000:
            statutory_max = 400_000_000
        else:
            statutory_max = 200_000_000
    max_loan_ltv_cap = min(ltv_limit, statutory_max)

    reason = (
        f"주소({user.house_address})는 **{region_grade}**이며, "
        f"{borrower_type} 기준 LTV {base_ltv_rate * 100:.1f}%를 적용했습니다. "
        f"주택가격 {user.house_price:,.0f}원 기준 LTV 한도는 {ltv_limit:,.0f}원이며, "
        f"법정 최대한도 {statutory_max:,.0f}원을 적용하여 최종 LTV/CAP 한도는 **{max_loan_ltv_cap:,.0f}원**으로 산정되었습니다."
    )
    return max_loan_ltv_cap, reason, base_ltv_rate


##############################################################################################################
# --- 4. 상환액 · DSR 계산 ---
##############################################################################################################

def calc_monthly_payment(principal: float, annual_rate: float, years: int) -> float:
    """원리금균등분할상환 월 상환액. annual_rate는 소수(예: 0.04)."""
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
    """(희망 대출액 기준 DSR, DSR 한도 기준 최대 대출 가능액)을 반환합니다. rate는 소수."""
    if annual_income <= 0 or term_years <= 0 or rate <= 0:
        return 0.0, 0.0
    monthly_payment = calc_monthly_payment(desired_loan, rate, term_years)
    dsr = monthly_payment * 12 / annual_income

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
# --- 5. 약관 DB 추출 ---
##############################################################################################################

# 고정금리(locked) / 변동금리(adaptive) 범위
RE_LOCKED_RANGE = re.compile(
    r'locked_rate_scheme\s*:\s*(?:floor_rate_value\s*(?P<min>\d{1,2}(?:\.\d+)?)\s*%)'
    r'[^~]*~[^~]*'
    r'(?:ceiling_rate_value\s*(?P<max>\d{1,2}(?:\.\d+)?)\s*%)', re.I | re.S)

RE_ADAPTIVE_RANGE = re.compile(
    r'adaptive_rate_scheme\s*:\s*(?:floor_rate_value\s*(?P<min>\d{1,2}(?:\.\d+)?)\s*%)'
    r'[^~]*~[^~]*'
    r'(?:ceiling_rate_value\s*(?P<max>\d{1,2}(?:\.\d+)?)\s*%)', re.I | re.S)

# 상품 LTV '한도' 정규식
# 약관에 나오는 LTV 수치 대부분은 한도가 아니라 우대금리 조건("LTV 40%이하 : 연 0.1%p")이나
# 금리 산정 기준("LTV60% 기준")입니다. 그래서 '최대'가 붙은 문맥만 상품 한도로 인정합니다.
#   예) "담보인정비율 최대 80% 적용가능", "최대적용가능 LTV : 규제지역 50%, 생애최초 80%, 기본비율 70%"
RE_LTV_LIMIT = re.compile(
    r'(?:최대\s*적용\s*가능\s*(?:LTV|담보인정비율)'
    r'|(?:LTV|담보인정비율)\s*(?:은|는|:)?\s*최대'
    r'|최대\s*(?:LTV|담보인정비율))'
    r'(?P<tail>[^\n]{0,80})',
    re.I,
)
# tail 안의 정수 퍼센트(0.10% 같은 금리, 0.1%p 같은 우대폭은 제외)
RE_PERCENT_INT = re.compile(r'(?<![\d.])(\d{2,3})\s*%(?!\s*p)', re.I)

# 제출 서류: 키워드 뒤 내용을 다음 빈 줄 / 다음 키워드 / 텍스트 끝까지 캡처
RE_DOCS = re.compile(
    r'(필요서류|제출서류|관련서류|대출준비서류|선택서류)\s*[:\s]*(.*?)(?:\n\n|\n\s*(?:필요서류|제출서류|관련서류|대출준비서류|선택서류)|$)',
    re.I | re.S
)


def _extract_product_ltv(text: str) -> Optional[float]:
    """약관 텍스트에서 상품 자체의 최대 LTV(%)를 추출합니다. 한도 문맥이 없으면 None."""
    for m in RE_LTV_LIMIT.finditer(text):
        tail = m.group("tail")
        # 다음 항목('- 대출한도:' 등)으로 넘어가기 전까지만 봅니다.
        tail = re.split(r'\s-\s|\s\d+\.\s|[가-하]\.\s|▪|※', tail)[0]
        values = [float(v) for v in RE_PERCENT_INT.findall(tail) if 10 <= float(v) <= 100]
        if values:
            # 차주 유형별로 여러 값이 나열된 경우 상품이 허용하는 최대치를 씁니다.
            # 규제지역·차주 유형별 제한은 compute_policy_ltv_and_reason의 정책 LTV가 따로 적용합니다.
            return max(values)
    return None


def _clean_rate(v: Optional[float]) -> Optional[float]:
    """비정상 금리(0.5% 미만, 30% 초과)는 None으로 처리합니다."""
    if v is None or v < 0.5 or v > 30:
        return None
    return v


def _extract_rate_range(pattern: re.Pattern, text: str) -> Tuple[Optional[float], Optional[float]]:
    m = pattern.search(text)
    if not m:
        return None, None
    lo, hi = _clean_rate(float(m.group('min'))), _clean_rate(float(m.group('max')))
    if lo is not None and hi is not None and lo > hi:
        lo, hi = hi, lo
    return lo, hi


def extract_fixed_variable_rates_and_ltv(text: str) -> Tuple[
        Optional[float], Optional[float], Optional[float], Optional[float], Optional[float]]:
    """텍스트에서 (locked_min, locked_max, adaptive_min, adaptive_max, ltv)를 추출합니다."""
    if not text:
        return None, None, None, None, None
    t = re.sub(r'\s+', ' ', text)
    locked_min, locked_max = _extract_rate_range(RE_LOCKED_RANGE, t)
    adaptive_min, adaptive_max = _extract_rate_range(RE_ADAPTIVE_RANGE, t)
    ltv = _extract_product_ltv(t)
    return locked_min, locked_max, adaptive_min, adaptive_max, ltv


def extract_document_info(text: str) -> str:
    """상품 텍스트에서 제출 서류 관련 정보를 추출합니다."""
    if not text:
        return "제출 서류 정보 없음."

    text = text.replace('\r\n', '\n').replace('\r', '\n')
    extracted_info = []
    for keyword, content in RE_DOCS.findall(text):
        content_clean = content.strip()
        if len(content_clean) > 500:
            content_clean = content_clean[:500] + "..."
        if content_clean:
            extracted_info.append(f"**{keyword}**: {content_clean}")

    return "\n".join(extracted_info) if extracted_info else "제출 서류 정보 없음."


def _ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    """필수 컬럼 확인 및 숫자 컬럼 타입 조정"""
    rate_cols = ["locked_min", "locked_max", "adaptive_min", "adaptive_max", "max_ltv"]
    for col in REQUIRED_COLS:
        if col not in df.columns:
            df[col] = float("nan") if col in rate_cols else ""
    for col in rate_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def fetch_all_products(conn: sqlite3.Connection) -> List[Dict[str, str]]:
    """DB의 테이블 하나 = 상품 하나. 각 테이블의 data_value를 이어 붙여 원문을 만듭니다."""
    tables = [row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    products = []
    for table in tables:
        if table.lower() == 'sqlite_sequence':
            continue
        try:
            rows = conn.execute(f'SELECT data_value FROM "{table}"').fetchall()
        except Exception:
            continue
        products.append({
            "source_table": table.replace('_data', '').replace('_terms', '').strip(),
            "raw_text": "\n".join(str(row[0]) for row in rows),
        })
    return products


def guess_bank_and_product(source_table: str) -> Tuple[str, str]:
    """테이블 이름('은행명_상품명')에서 은행명과 상품명을 유추합니다."""
    src = (source_table or "").strip()
    parts = src.split('_', 1)
    bank, product = (parts[0].strip(), parts[1].strip()) if len(parts) == 2 else (src, "약관")
    bank = re.sub(r'(은행|저축은행|주식회사)$', '', bank).strip()
    product = product.replace("상품설명서", "").replace("상품약관", "").strip()
    return bank or "미상", product or "약관"


def build_df_from_sqlite(db_path: str) -> pd.DataFrame:
    """SQLite 약관 DB에서 상품 DataFrame을 만듭니다. DB가 없으면 빈 DataFrame."""
    if not os.path.exists(db_path):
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
        bank, product = guess_bank_and_product(r["source_table"])
        doc_text = r["raw_text"].strip()
        locked_min, locked_max, adaptive_min, adaptive_max, ltv = extract_fixed_variable_rates_and_ltv(doc_text)
        out.append({
            "bank": bank,
            "product": product,
            "locked_min": locked_min,
            "locked_max": locked_max,
            "adaptive_min": adaptive_min,
            "adaptive_max": adaptive_max,
            "max_ltv": ltv,
            "doc_text": doc_text[:8000],
            "documents_required": extract_document_info(doc_text),
        })

    return _ensure_columns(pd.DataFrame(out))


##############################################################################################################
# --- 6. RAG (약관·정책 근거 검색) ---
##############################################################################################################

def chunk_text(text: str, max_chars: int = 400) -> List[str]:
    """줄 단위로 max_chars 이하가 되도록 텍스트를 나눕니다."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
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
    """OpenAI Embedding을 사용하여 텍스트 리스트를 임베딩합니다."""
    if not texts:
        return np.zeros((0, 1536), dtype=np.float32)

    try:
        resp = client.embeddings.create(model="text-embedding-3-small", input=texts)
        return np.array([d.embedding for d in resp.data], dtype=np.float32)
    except Exception:
        # TODO: 임베딩 실패 시 무작위 벡터로 대체되어 근거가 랜덤하게 선택됩니다. 실패를 드러내도록 개선 필요.
        return np.random.rand(len(texts), 1536).astype(np.float32)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """두 벡터 집합의 코사인 유사도를 계산합니다 (a: N x D, b: D)."""
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0] if a.ndim > 1 else 0,), dtype=np.float32)
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    b_norm = b / (np.linalg.norm(b) + 1e-8)
    return np.dot(a_norm, b_norm)


def load_policy_corpus_from_db() -> None:
    """정책 DB의 모든 테이블 텍스트를 청크로 나눠 POLICY_CHUNKS에 저장합니다."""
    global POLICY_CHUNKS
    POLICY_CHUNKS = []

    if not os.path.exists(POLICY_DB_PATH):
        return

    try:
        conn = sqlite3.connect(POLICY_DB_PATH)
        tables_df = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table';", conn)
        table_names = [name for name in tables_df["name"].tolist() if not name.startswith("sqlite_")]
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
            corpus = "\n\n".join(pd.concat(all_text_series, ignore_index=True).tolist())
            POLICY_CHUNKS = chunk_text(corpus, max_chars=400)
    except Exception:
        POLICY_CHUNKS = []


def retrieve_terms_for_product(row: pd.Series) -> str:
    """상품 텍스트와 정책 텍스트를 결합하여 RAG에 사용할 핵심 문서를 검색합니다."""
    product_chunks = chunk_text(str(row.get("doc_text", "") or ""), max_chars=400)
    all_chunks = product_chunks + (POLICY_CHUNKS or [])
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

    top_idx = np.argsort(sims)[::-1][:min(3, len(all_chunks))]
    return "\n\n".join(all_chunks[i] for i in top_idx)


##############################################################################################################
# --- 7. 추천 로직 (필터 → 스코어링 → LLM 설명) ---
##############################################################################################################

def _nan_to_none(v):
    """NaN/None을 None으로, 나머지는 float로 바꿉니다 (Pydantic·JSON 직렬화용)."""
    if v is None:
        return None
    try:
        return None if pd.isna(v) else float(v)
    except (TypeError, ValueError):
        return None


def _fmt_rate(r: pd.Series, user_pref: Literal["고정", "변동"]) -> str:
    """사용자 선호에 따라 고정/변동 금리 정보를 보기 좋은 문자열로 변환합니다."""
    if bool(r.get("rate_is_estimated", False)):
        return f"자료상 금리 미기재 (계산 시 연 {DEFAULT_RATE_PCT:.2f}% 가정)"

    rmin = _nan_to_none(r.get("final_rate_min"))
    rmax = _nan_to_none(r.get("final_rate_max"))
    if rmin is None and rmax is None:  # score_products 이전 단계에서 호출된 경우
        prefix = "locked" if user_pref == "고정" else "adaptive"
        rmin = _nan_to_none(r.get(f"{prefix}_min"))
        rmax = _nan_to_none(r.get(f"{prefix}_max"))

    used = r.get("rate_type_used") or user_pref
    label = "" if used == user_pref else f" ({used}금리 기준)"

    if rmin is not None and rmax is not None: return f"{rmin:.2f}%~{rmax:.2f}%{label}"
    if rmin is not None: return f"{rmin:.2f}%{label}"
    if rmax is not None: return f"{rmax:.2f}%{label}"
    return f"자료상 {user_pref}금리 미기재"


def _safe_parse_json(s: str) -> dict:
    """코드블록 등이 섞인 LLM 응답에서 JSON을 안전하게 파싱합니다."""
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


EXPLAIN_PROMPT = """
너는 한국의 은행 주택담보대출 전문 상담 직원이며, 대출 상품을 과도하게 권유하지 않고 사용자의 입력 정보와 수치 데이터를 기반으로 차분하고 신뢰감 있는 설명을 제공해야 한다.
사용자의 상황에 맞춰 해당 상품을 추천하는 이유를 한국어로 정확히 3문장으로 작성하되, 각 문장은 100자 이내, 전체는 300자 이내로 제한한다.
1문장에서는 상품이 사용자의 조건과 목적에 어떻게 부합하는지 핵심을 요약하고,
2문장에서는 금리·최대 대출 가능액·월 상환액·DSR·LTV·규제지역 여부 등 제공된 수치와 정책 기준을 근거로 장점을 설명하며
가능하면 “이 상품은 규제지역 기준 LTV 40%가 적용되어 최대 ○○억까지 가능하여…”처럼 자연스럽게 포함한다.
3문장에서는 상환 부담 변화나 금리 변동 가능성 등 사용자가 알아야 할 주의사항을 간단히 언급하고,
3문장을 말한 뒤에는 절대 추가 설명을 하지 않으며 마지막 문장은 반드시 마침표로 끝낸다.
모든 설명은 제공된 수치와 약관 정보만을 근거로 하며, 추측·과장·정책 확정 표현·과도한 영업 멘트는 절대 포함하지 않는다.
사용자 정보는 [사용자], 후보 상품은 [후보]로 주어진다.
반드시 유효한 JSON 형식으로만 응답하세요.

출력 형식:
{"recommendations":[
    {"bank":"OO","product":"...", "rate_range":"3.5%~4.8%","why":"..."},
    ...
]}
"""


def rule_filter(df: pd.DataFrame, u: UserInput, rc: List[ReasoningStep]) -> pd.DataFrame:
    """정책 LTV, 상품 LTV, DSR 기준으로 상품을 하드 필터링합니다."""
    if df.empty:
        rc.append(ReasoningStep(step="1차 필터", detail="데이터프레임이 비어 있어 필터링을 건너뜁니다."))
        return df.copy()

    # DSR 한도 (5% 금리, DSR 40% 가정)
    _, max_loan_dsr = compute_dsr_eligibility(
        annual_income=u.annual_income,
        desired_loan=u.desired_loan_amount,
        rate=0.05,
        term_years=u.loan_term_years,
        dsr_limit=0.4,
    )
    # 정책 LTV 한도 (LTV 한도와 법정 최대한도 중 작은 값)
    max_loan_ltv_cap, _, _ = compute_policy_ltv_and_reason(u)

    out = df.copy()

    # 1. 정책 LTV 필터: 희망액이 한도를 넘으면 모든 상품 제외
    if u.desired_loan_amount > max_loan_ltv_cap:
        reason = (
            f"원하는 대출금액({u.desired_loan_amount:,.0f}원)이 정책 LTV/CAP 한도 "
            f"({max_loan_ltv_cap:,.0f}원)를 초과하여 모든 상품 후보에서 제외됩니다."
        )
        out = out.iloc[0:0]
    else:
        reason = "원하는 대출금액이 정책 LTV/CAP 한도를 충족하여 상품 유지."
    rc.append(ReasoningStep(step="정책 LTV 필터", detail=reason))
    if out.empty:
        return out

    # 2. 상품 LTV 필터: 상품 자체 최대 LTV 기준 한도를 넘는 상품 제외 (LTV 정보가 없으면 통과)
    ltv_max_prod = pd.to_numeric(out["max_ltv"], errors='coerce').fillna(100)
    out = out[u.desired_loan_amount <= ltv_max_prod * u.house_price / 100.0]
    rc.append(ReasoningStep(step="상품 LTV 필터", detail=f"상품 LTV 기준 한도 초과 상품 제외, {len(out)}건 유지"))
    if out.empty:
        return out

    # 3. DSR 필터: 희망액이 DSR 40% 기준 최대 가능액을 넘으면 모든 상품 제외
    if u.desired_loan_amount > max_loan_dsr:
        reason_dsr = (
            f"원하는 대출금액({u.desired_loan_amount:,.0f}원)이 DSR 한도 기준 최대 가능액 "
            f"({max_loan_dsr:,.0f}원)을 초과하여 모든 상품에서 제외됩니다."
        )
        out = out.iloc[0:0]
    else:
        reason_dsr = "원하는 대출금액이 DSR 한도를 충족하여 상품 유지."
    rc.append(ReasoningStep(step="사용자 데이터 맞춤 DSR 필터", detail=reason_dsr))

    return out.copy()


def score_rule(product: pd.Series, user: UserInput, loan_amount: float) -> float:
    """금리(50%), 한도 여유(20%), 선호 금리유형(15%), 상환기간(15%)으로 점수를 매깁니다."""
    score = 0.0
    user_pref_prefix = "locked" if user.fixed_or_variable_pref == "고정" else "adaptive"
    other_pref_prefix = "adaptive" if user_pref_prefix == "locked" else "locked"

    # 1) 금리 점수 (낮을수록 점수↑). 선호 금리가 없으면 다른 금리, 둘 다 없으면 가정 금리 사용
    rmin = product.get(f"{user_pref_prefix}_min")
    rmax = product.get(f"{user_pref_prefix}_max")
    if pd.isna(rmin) and pd.isna(rmax):
        rmin = product.get(f"{other_pref_prefix}_min")
        rmax = product.get(f"{other_pref_prefix}_max")
    rmin = rmin if pd.notna(rmin) else (rmax if pd.notna(rmax) else DEFAULT_RATE_PCT)
    rmax = rmax if pd.notna(rmax) else rmin
    avg_rate = (rmin + rmax) / 2
    score += max(0, 100 - avg_rate * 10) * 0.5

    # 2) 대출 한도 점수 (희망액 대비 상품 LTV 한도의 여유)
    ltv_max_prod = product.get("max_ltv") if pd.notna(product.get("max_ltv")) and product.get("max_ltv") > 0 else 100
    limit_ratio = (ltv_max_prod * user.house_price / 100.0) / loan_amount
    limit_score = 0 if limit_ratio < 1 else min(100, (limit_ratio - 1) * 200)
    score += limit_score * 0.2

    # 3) 선호 금리 유형 적합도 (선호 유형 있음 100, 다른 유형만 있음 50, 없음 0)
    if pd.notna(product.get(f"{user_pref_prefix}_min")) or pd.notna(product.get(f"{user_pref_prefix}_max")):
        pref_score = 100
    elif pd.notna(product.get(f"{other_pref_prefix}_min")) or pd.notna(product.get(f"{other_pref_prefix}_max")):
        pref_score = 50
    else:
        pref_score = 0
    score += pref_score * 0.15

    # 4) 상환기간 적합도
    # NOTE: 현재 DB에는 min_period/max_period가 없어 항상 기본값(10~40년)으로 판단합니다.
    min_p = product.get("min_period") if pd.notna(product.get("min_period")) else 10
    max_p = product.get("max_period") if pd.notna(product.get("max_period")) else 40
    period_score = 100 if min_p <= user.loan_term_years <= max_p else 0
    score += period_score * 0.15

    return score


def score_products(df: pd.DataFrame, u: UserInput, rc: List[ReasoningStep]) -> pd.DataFrame:
    """필터링된 상품에 스코어를 매기고, 예상 지표를 추가합니다."""
    if df.empty:
        return df

    max_loan_ltv_cap, ltv_reason, _ = compute_policy_ltv_and_reason(u)
    rc.append(ReasoningStep(step="정책 LTV 한도", detail=ltv_reason))

    _, max_loan_dsr_strict = compute_dsr_eligibility(
        annual_income=u.annual_income,
        desired_loan=1.0,
        rate=0.05,
        term_years=u.loan_term_years,
        dsr_limit=0.4,
    )
    rc.append(ReasoningStep(step="정책 DSR 한도",
                            detail=f"스코어링을 위한 DSR 40% 기준 최대 가능액: {max_loan_dsr_strict:,.0f}원"))

    user_pref = u.fixed_or_variable_pref
    prefix = "locked" if user_pref == "고정" else "adaptive"
    other_prefix = "adaptive" if user_pref == "고정" else "locked"

    def apply_metrics_and_score(r):
        # 선호 금리 → 없으면 다른 금리 유형 (어떤 유형을 썼는지 기록)
        rate_type_used = user_pref
        rmin = _nan_to_none(r.get(f"{prefix}_min"))
        rmax = _nan_to_none(r.get(f"{prefix}_max"))
        if rmin is None and rmax is None:
            rate_type_used = "변동" if user_pref == "고정" else "고정"
            rmin = _nan_to_none(r.get(f"{other_prefix}_min"))
            rmax = _nan_to_none(r.get(f"{other_prefix}_max"))

        # 둘 다 없으면 계산에만 가정 금리를 쓰고, 표시용 금리(final_rate_*)는 비워 둡니다.
        rate_is_estimated = rmin is None and rmax is None
        if rate_is_estimated:
            rate_for_calc = DEFAULT_RATE_PCT
        else:
            rmin = rmin if rmin is not None else rmax
            rmax = rmax if rmax is not None else rmin
            rate_for_calc = (rmin + rmax) / 2.0

        dsr, _ = compute_dsr_eligibility(
            annual_income=u.annual_income,
            desired_loan=u.desired_loan_amount,
            rate=rate_for_calc / 100.0,
            term_years=u.loan_term_years,
            dsr_limit=0.4,
        )

        ltv_max_prod = r.get("max_ltv")
        max_loan_product = (u.house_price * (ltv_max_prod / 100.0)
                            if pd.notna(ltv_max_prod) and ltv_max_prod > 0 else float('inf'))

        # 최대 가능액: 정책/법정 LTV 한도, DSR 한도(5% 가정), 상품 자체 LTV 한도 중 최소값
        max_possible_loan = min(max_loan_ltv_cap, max_loan_dsr_strict, max_loan_product)

        return pd.Series({
            "score": round(score_rule(r, u, u.desired_loan_amount), 2),
            "final_rate_min": rmin,
            "final_rate_max": rmax,
            "rate_type_used": rate_type_used,
            "rate_is_estimated": rate_is_estimated,
            "rate_for_calc": rate_for_calc,
            "estimated_monthly_payment": calc_monthly_payment(
                u.desired_loan_amount, rate_for_calc / 100.0, u.loan_term_years),
            "estimated_dsr": round(dsr, 3),
            "max_possible_loan": max_possible_loan,
        })

    out = df.copy()
    out = pd.concat([out, out.apply(apply_metrics_and_score, axis=1)], axis=1)
    out = out.sort_values("score", ascending=False)
    rc.append(ReasoningStep(step="스코어링",
                            detail=f"요청된 4가지 기준(금리, 한도, 선호유형, 기간)을 종합하여 → {len(out)}건에 점수 부여"))
    return out


def _fallback_why(r: pd.Series, u: UserInput) -> str:
    """LLM 설명이 없을 때 쓰는 규칙 기반 설명. 수치만 전달하고 평가성 표현은 쓰지 않습니다."""
    pref = u.fixed_or_variable_pref
    rate_range_fmt = _fmt_rate(r, pref)
    if bool(r.get("rate_is_estimated", False)):
        rate_note = f"약관에서 금리를 확인하지 못해 연 {DEFAULT_RATE_PCT:.2f}%를 가정해 계산했습니다."
    elif r.get("rate_type_used", pref) != pref:
        rate_note = (f"이 상품은 {pref}금리 정보가 없어 {r.get('rate_type_used')}금리 "
                     f"{rate_range_fmt.split(' (')[0]} 기준으로 계산했습니다.")
    else:
        rate_note = f"선호하신 {pref}금리 기준 예상 금리는 {rate_range_fmt}입니다."

    return (
        f"{rate_note} "
        f"정책 LTV·DSR 기준 최대 대출 가능액은 약 {r['max_possible_loan']:,.0f}원이며, "
        f"희망액 {u.desired_loan_amount:,.0f}원 기준 월 상환액은 약 {r['estimated_monthly_payment']:,.0f}원, "
        f"예상 DSR은 {r['estimated_dsr']:.1%}입니다. "
        f"실제 금리와 한도는 우대 조건·심사 결과에 따라 달라질 수 있습니다."
    )


def _to_rec_item(r: pd.Series, u: UserInput, why: str) -> RecItem:
    """스코어링된 상품 행과 설명으로 RecItem을 만듭니다. 수치는 항상 계산값을 씁니다."""
    return RecItem(
        bank=r["bank"], product=r["product"], term_years=u.loan_term_years,
        rate_min=_nan_to_none(r["final_rate_min"]),
        rate_max=_nan_to_none(r["final_rate_max"]),
        rate_range=_fmt_rate(r, u.fixed_or_variable_pref),
        estimated_monthly_payment=r["estimated_monthly_payment"],
        estimated_dsr=r["estimated_dsr"],
        max_possible_loan=r["max_possible_loan"],
        score=r["score"],
        why=why,
        documents_required=r.get("documents_required", "제출 서류 정보 없음."),
    )


def llm_explain_and_finalize(u: UserInput, top_df: pd.DataFrame) -> List[RecItem]:
    """상위 후보에 대해 LLM 추천 이유를 생성하고(실패 시 규칙 기반 설명), RAG 근거를 붙입니다."""
    if top_df.empty:
        return []
    head = top_df.head(5).copy()
    head['rate_range_fmt'] = head.apply(lambda r: _fmt_rate(r, u.fixed_or_variable_pref), axis=1)

    top_rows_for_llm = head[[
        "bank", "product", "rate_range_fmt", "estimated_dsr", "max_possible_loan", "score"
    ]].rename(columns={'rate_range_fmt': 'rate_range'}).to_dict(orient="records")

    outs: List[RecItem] = []

    # 1. LLM 설명 생성 (LLM이 고른 순서대로 최대 3개)
    try:
        completion = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": EXPLAIN_PROMPT},
                {"role": "user", "content": f"[사용자]{u.model_dump_json(exclude_none=True)}\n"
                                            f"[후보]{json.dumps(top_rows_for_llm, ensure_ascii=False)}"},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        data = _safe_parse_json(completion.choices[0].message.content)

        for item in data.get("recommendations", [])[:3]:
            try:
                llm_rec = RecItemLLM(**item)
            except Exception:
                continue
            match = head[(head['bank'] == llm_rec.bank) & (head['product'] == llm_rec.product)]
            if not match.empty:
                outs.append(_to_rec_item(match.iloc[0], u, why=llm_rec.why))
    except Exception:
        pass

    # 2. LLM 호출·파싱 실패 또는 3개 미만이면 점수 순으로 규칙 기반 설명을 채움
    for _, r in head.iterrows():
        if len(outs) >= 3:
            break
        if any(o.product == r["product"] and o.bank == r["bank"] for o in outs):
            continue
        outs.append(_to_rec_item(r, u, why=_fallback_why(r, u)))

    # 3. RAG 근거 추가
    for rec in outs:
        product_row = head[(head['bank'] == rec.bank) & (head['product'] == rec.product)]
        evidence_text = retrieve_terms_for_product(product_row.iloc[0])
        rec.evidence = [e.strip() for e in evidence_text.split('\n\n') if e.strip()]

    return outs[:3]


# DB가 없을 때 쓰는 예시 상품
_DUMMY_PRODUCTS = [
    {
        "bank": "A은행", "product": "고정형 주담대",
        "locked_min": 3.8, "locked_max": 4.9, "adaptive_min": 4.0, "adaptive_max": 5.1,
        "max_ltv": 70,
        "doc_text": "상품설명서: 고정 금리 3.8% ~ 4.9% 적용. 최대 LTV 70%까지 가능합니다.",
    },
    {
        "bank": "B은행", "product": "변동형 주담대",
        "locked_min": 4.1, "locked_max": 5.2, "adaptive_min": 3.5, "adaptive_max": 4.5,
        "max_ltv": 60,
        "doc_text": "상품설명서: 변동 금리는 3.5%부터 시작. LTV는 60%이며, 우대 조건 적용 시 최저 금리 3.5% 적용.",
    },
    {
        "bank": "C은행", "product": "생애최초론",
        "locked_min": 4.1, "locked_max": 5.2, "adaptive_min": float('nan'), "adaptive_max": float('nan'),
        "max_ltv": 70,
        "doc_text": "정책형 상품: 생애최초 주택 구매자만 신청 가능. 고정 금리 4.1%~5.2% 적용. 30년 만기까지 지원합니다.",
    },
]


def recommend_loans(df: pd.DataFrame, user: UserInput) -> RecOutput:
    """필터 → 스코어링 → 설명 생성 전체 추천 프로세스를 실행합니다."""
    rc: List[ReasoningStep] = []

    if df.empty:
        df = _ensure_columns(pd.DataFrame(_DUMMY_PRODUCTS))

    cand = rule_filter(df, user, rc)
    scored = score_products(cand, user, rc)
    recs = llm_explain_and_finalize(user, scored)

    rc.append(ReasoningStep(step="완료", detail=f" 총 {len(recs)}개 추천"))
    return RecOutput(user=user, recommendations=recs, reasoning_chain=rc)


def run_recommender(user_input_dict: dict) -> dict:
    """프론트엔드 API용 함수. 화면 입력 dict를 파싱해 추천 결과 dict를 반환합니다."""
    load_policy_corpus_from_db()
    df_products = build_df_from_sqlite(PRODUCT_DB_PATH)

    term_years = _parse_term_years(str(user_input_dict.get('loan_term_years', '20년')))
    annual_income_val = _parse_annual_income(str(user_input_dict.get('annual_income', '0')))

    # '무주택' → 0, '1주택' → 1, '2주택 이상' → 2
    houses_owned_str = str(user_input_dict.get('house_owned', '무주택'))
    houses_num = re.search(r'\d+', houses_owned_str)
    houses_owned_val = 0 if houses_owned_str.startswith('무') else (int(houses_num.group(0)) if houses_num else 1)

    is_first_homebuyer_val = str(user_input_dict.get('is_first_homebuyer', '아니오')).startswith('예')
    rate_type_str = str(user_input_dict.get('rate_type', '고정금리'))
    fixed_or_variable_pref_val: Literal["고정", "변동"] = "고정" if "고정" in rate_type_str else "변동"

    print(f"  - 대출 기간(년): {term_years}")
    print(f"  - 연소득(원): {annual_income_val:,.0f}")
    print(f"  - 주택 보유 수: {houses_owned_val} 주택")
    print(f"  - 생애최초 여부(bool): {is_first_homebuyer_val}")
    print(f"  - 선호 금리 유형: {fixed_or_variable_pref_val}")

    user = UserInput(
        house_price=float(user_input_dict.get("house_price", 0)),
        desired_loan_amount=float(user_input_dict.get("desired_loan_amount", 0)),
        loan_term_years=term_years,
        annual_income=annual_income_val,
        houses_owned=houses_owned_val,
        is_first_homebuyer=is_first_homebuyer_val,
        property_type=user_input_dict.get("property_type", "아파트"),
        house_address=user_input_dict.get("house_address", "서울시 강남구"),
        fixed_or_variable_pref=fixed_or_variable_pref_val,
    )

    return recommend_loans(df_products, user).model_dump(exclude_none=True)


##############################################################################################################
# --- 8. 상담 챗봇 (LangChain 메모리) ---
##############################################################################################################

chat_llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)


def new_chat_memory() -> ConversationSummaryBufferMemory:
    """사용자(세션)마다 독립된 대화 메모리를 만듭니다.
    최근 대화가 max_token_limit을 초과하면 요약해서 저장합니다."""
    return ConversationSummaryBufferMemory(
        llm=chat_llm,                 # 대화 요약에 사용할 LLM
        max_token_limit=7000,         # 최근 대화 토큰 수가 이 값을 넘으면 요약
        memory_key='chat_history',    # 프롬프트의 MessagesPlaceholder 이름과 일치
        return_messages=True,         # 메시지 리스트 형태로 반환
    )


# CLI 테스트(main) 등 세션 개념이 없는 곳에서 쓰는 기본 메모리.
# 웹 서버는 세션마다 new_chat_memory()로 만든 메모리를 invoke_chain(memory=...)에 넘깁니다.
memory = new_chat_memory()

system_prompt = (
        "당신은 주택담보대출 상품 추천 및 상담 전문가입니다. "
        "사용자의 질문에 응답할 때, 도구(run_recommender)를 호출할지 결정합니다. "
        "도구 호출에 필요한 모든 정보가 있을 때만 도구를 호출해야 합니다. "
        "만약 이전에 추천 결과가 메모리에 있다면, 도구를 다시 호출하지 않고 메모리 내용을 참조하여 답변하세요."
        "항상 가장 최근 도구 호출 결과 한 번만 기준으로 답하라"
        "가장 최근 결과가 ‘추천 없음’일 경우, 과거에 있었던 추천 목록은 사용하지 말라"
        "** 대신 [] 이걸로 출력해줘  "
    )

prompt = ChatPromptTemplate.from_messages(
    [
        ('system', system_prompt),
        MessagesPlaceholder(variable_name='chat_history'),
        ('human', '{question}'),
    ]
)


def _build_chain(mem: ConversationSummaryBufferMemory):
    """주어진 메모리의 대화 기록을 프롬프트에 넣는 체인을 만듭니다."""
    return (
        RunnablePassthrough.assign(
            chat_history=lambda _: mem.load_memory_variables({})['chat_history']
        )
        | prompt
        | chat_llm
    )


def invoke_chain(
    question: Optional[str] = None,
    tool_output: Optional[List[Dict[str, Any]]] = None,
    memory: Optional[ConversationSummaryBufferMemory] = None,
):
    """
    추천 결과(tool_output)를 메모리에 반영하거나, 질문(question)에 답하고 대화를 메모리에 저장합니다.

    tool_output 의미:
      None  → 추천 결과 변경 없음. 기존 메모리를 그대로 사용 (채팅 질문은 항상 None으로 호출)
      []    → 현재 조건에서 추천 없음. 과거 추천이 섞이지 않도록 메모리를 비움
      [...] → 새 추천 결과. 메모리를 비우고 최신 추천만 저장
    memory: 세션별 메모리. 생략하면 모듈 기본 메모리를 사용합니다.
    """
    mem = memory if memory is not None else globals()["memory"]

    # 1. 추천 결과 반영 (가장 최근 추천 한 번만 기준이 되도록 항상 비우고 다시 저장)
    if tool_output is not None:
        mem.clear()
        if tool_output:
            summary_list = []
            for rec in tool_output:
                summary_list.append({
                    "은행": rec['bank'],
                    "상품": rec['product'],
                    "금리범위": rec.get('rate_range', '정보 없음'),
                    "최대대출가능액": f"{rec['max_possible_loan']:,.0f}원",
                    "추천이유": rec['why'],
                })
            summary_json = json.dumps(summary_list, indent=2, ensure_ascii=False)
            mem.save_context(
                {'input': '주택담보대출 추천해줘'},
                {'output': f"추천 상품 목록 (참조): {summary_json}"},
            )

    # 2. 질문 처리
    if question:
        result = _build_chain(mem).invoke({'question': question})
        mem.save_context({'input': question}, {'output': result.content})
        return result

    return None


##############################################################################################################
# --- CLI 테스트: python rec_product_logic_conv_F.py ---
##############################################################################################################

def main():
    """예시 입력으로 추천과 챗봇 질의를 한 번 실행합니다."""
    sample_input = {
        'house_address': '광주광역시',
        'property_type': '아파트',
        'house_price': 500_000_000,
        'desired_loan_amount': 200_000_000,
        'annual_income': '10000~15000',
        'loan_term_years': '30년',
        'house_owned': '무주택',
        'is_first_homebuyer': '예',
        'rate_type': '변동금리',
    }

    try:
        result = run_recommender(sample_input)
    except Exception as e:
        print(f"[ERROR] 추천 실행 실패: {e.__class__.__name__}: {e}")
        sys.exit(1)

    for step in result['reasoning_chain']:
        print(f"[{step['step']}] {step['detail']}")
    for i, rec in enumerate(result['recommendations'], 1):
        print(f"{i}. {rec['bank']} {rec['product']} | {rec['rate_range']} | 최대 {rec['max_possible_loan']:,.0f}원")

    invoke_chain(tool_output=result['recommendations'])
    for q in ['방금 추천해준 상품 중 첫번째 상품의 금리 범위와 추천 이유는 뭐였지?',
              '조금전 이야기한 상품에 대한 차이를 비교해줘']:
        print(f"\nQ: {q}\nA: {invoke_chain(question=q).content}")


if __name__ == "__main__":
    main()
