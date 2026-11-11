from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel
from typing import Any, Dict, List
import math
import os
import threading
import time
import uuid

from rec_product_logic_conv_F import run_recommender, invoke_chain, new_chat_memory

app = FastAPI()

# templates / static 연결
# (CORS 미들웨어는 제거했습니다. 프론트엔드가 같은 서버에서 제공되므로 필요 없고,
#  allow_origins=["*"]는 다른 사이트에서도 API를 호출할 수 있게 열어 둡니다.)
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")
# assets/*.glb는 저장소에 포함하지 않으므로, 새로 clone해 폴더가 없으면 빈 폴더를 만들어 둡니다.
# (폴더가 없으면 StaticFiles가 서버 시작 시 에러를 냅니다. glb가 없으면 배너 3D 장면만 404로 빠집니다.)
os.makedirs("assets", exist_ok=True)
app.mount("/assets", StaticFiles(directory="assets"), name="assets")


# ---------------------------
# 사용자 입력 모델
# ---------------------------
class Page1Data(BaseModel):
    loanAmount: int
    repaymentPeriod: str
    rateType: str  # HTML에서 보내는 이름 그대로 유지

class Page2Data(BaseModel):
    housePrice: int
    houseAddress: str
    collateralType: str

class Page3Data(BaseModel):
    income: str
    housingCount: str
    firstHome: str

class ChatRequest(BaseModel):
    message: str


# ---------------------------
# 세션별 상태 관리
# ---------------------------
# 이전에는 user_inputs / recommender_cache / LangChain memory / user_input.json이
# 서버 전체에 하나뿐이어서, 동시 접속 시 사용자끼리 입력과 대화가 섞였습니다.
# 이제 브라우저마다 쿠키(세션 ID)를 발급하고 상태를 세션별로 따로 보관합니다.
# NOTE: 메모리 저장소이므로 서버를 재시작하면 세션이 초기화되고, 워커를 여러 개 띄우면 공유되지 않습니다.
#       운영 환경에서는 Redis 같은 외부 저장소로 옮기는 것을 권장합니다.
SESSION_COOKIE = "mortgage_sid"
SESSION_TTL_SECONDS = 2 * 60 * 60  # 2시간 동안 요청이 없으면 세션 삭제


class SessionState:
    def __init__(self) -> None:
        self.inputs: Dict[str, Any] = {}          # 페이지 1~3 입력값
        self.recommendations: List[dict] = []     # 최근 추천 결과
        self.memory = new_chat_memory()           # 챗봇 대화 메모리
        self.last_seen = time.time()
        self.lock = threading.Lock()              # 같은 세션의 동시 요청 직렬화


_sessions: Dict[str, SessionState] = {}
_sessions_lock = threading.Lock()


def _purge_expired_sessions(now: float) -> None:
    expired = [sid for sid, s in _sessions.items() if now - s.last_seen > SESSION_TTL_SECONDS]
    for sid in expired:
        del _sessions[sid]


def get_session(request: Request) -> SessionState:
    sid = request.state.sid
    now = time.time()
    with _sessions_lock:
        _purge_expired_sessions(now)
        session = _sessions.get(sid)
        if session is None:
            session = _sessions[sid] = SessionState()
        session.last_seen = now
        return session


def reset_session(request: Request) -> None:
    with _sessions_lock:
        _sessions[request.state.sid] = SessionState()


def _is_valid_sid(sid: str) -> bool:
    return bool(sid) and len(sid) == 32 and all(c in "0123456789abcdef" for c in sid)


@app.middleware("http")
async def session_middleware(request: Request, call_next):
    if request.url.path.startswith(("/static", "/assets")):
        return await call_next(request)

    sid = request.cookies.get(SESSION_COOKIE, "")
    if not _is_valid_sid(sid):
        sid = uuid.uuid4().hex
    request.state.sid = sid

    response = await call_next(request)
    # 요청이 올 때마다 쿠키 만료 시간을 연장 (세션 TTL과 동일)
    response.set_cookie(
        SESSION_COOKIE, sid,
        max_age=SESSION_TTL_SECONDS, httponly=True, samesite="lax",
    )
    return response


def _sanitize_json(obj: Any) -> Any:
    """NaN/Infinity를 None(null)으로 바꿉니다. JSONResponse는 NaN이 있으면 직렬화에 실패합니다."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


# ---------------------------
# 페이지 렌더링
# ---------------------------
@app.get("/", response_class=HTMLResponse)
async def banner(request: Request):
    # 첫 화면 진입 시 '이 사용자'의 입력·추천·대화만 초기화
    reset_session(request)
    return templates.TemplateResponse(request, "banner.html")

@app.get("/page1", response_class=HTMLResponse)
async def page1(request: Request):
    return templates.TemplateResponse(request, "index.html")

@app.get("/page2", response_class=HTMLResponse)
async def page2(request: Request):
    return templates.TemplateResponse(request, "page2.html")

@app.get("/page3", response_class=HTMLResponse)
async def page3(request: Request):
    return templates.TemplateResponse(request, "page3.html")

@app.get("/loan_analysis", response_class=HTMLResponse)
def analysis_page(request: Request):
    return templates.TemplateResponse(request, "loan_analysis.html")

@app.get("/loan_products", response_class=HTMLResponse)
def loan_products_page(request: Request):
    return templates.TemplateResponse(request, "loan_products.html")

@app.get("/product_detail", response_class=HTMLResponse)
async def product_detail(request: Request):
    return templates.TemplateResponse(request, "product_detail.html")


# ---------------------------
# API (각 페이지 POST)
# ---------------------------
@app.post("/api/page1")
async def api_page1(data: Page1Data, request: Request):
    session = get_session(request)
    with session.lock:
        session.inputs["desired_loan_amount"] = data.loanAmount
        session.inputs["loan_term_years"] = data.repaymentPeriod
        session.inputs["rate_type"] = data.rateType
    return JSONResponse({"status": "ok"})

@app.post("/api/page2")
async def api_page2(data: Page2Data, request: Request):
    session = get_session(request)
    with session.lock:
        session.inputs["house_price"] = data.housePrice
        session.inputs["house_address"] = data.houseAddress
        session.inputs["property_type"] = data.collateralType
    return JSONResponse({"status": "ok"})

@app.post("/api/page3")
async def api_page3(data: Page3Data, request: Request):
    session = get_session(request)
    with session.lock:
        session.inputs["annual_income"] = data.income
        session.inputs["house_owned"] = data.housingCount
        session.inputs["is_first_homebuyer"] = data.firstHome
    return JSONResponse({"status": "ok"})


# 추천 계산은 DB 조회·임베딩·LLM 호출로 오래 걸리는 동기 작업이므로 일반 def로 둡니다.
# (FastAPI가 스레드풀에서 실행해 이벤트 루프를 막지 않습니다.)
@app.get("/api/recommendations")
def api_recommendations(request: Request):
    session = get_session(request)
    with session.lock:
        rec_result = run_recommender(dict(session.inputs))
        recommendations = rec_result.get("recommendations", []) if rec_result else []
        session.recommendations = recommendations
        # 추천이 있으면 최신 추천만 메모리에 저장, 없으면([]) 과거 추천이 남지 않도록 메모리 초기화
        invoke_chain(tool_output=recommendations, memory=session.memory)

    return JSONResponse(content=_sanitize_json(jsonable_encoder(rec_result)))


# LLM 호출이 동기(blocking)이므로 async def가 아니라 def로 둡니다.
# async def 안에서 동기 호출을 하면 응답이 올 때까지 서버 전체가 다른 요청을 처리하지 못합니다.
@app.post("/api/chat")
def chat(req: ChatRequest, request: Request):
    session = get_session(request)
    with session.lock:
        # 추천 결과는 /api/recommendations에서 이미 메모리에 반영했으므로 여기서는 다시 저장하지 않습니다.
        # (이전에는 질문할 때마다 같은 추천 목록이 메모리에 중복 저장됐습니다.)
        result = invoke_chain(question=req.message, tool_output=None, memory=session.memory)
    return {"reply": result.content}


@app.get("/reset-user-input")
async def reset_user_input(request: Request):
    """현재 사용자(세션)의 입력·추천 결과·대화 메모리를 초기화합니다."""
    reset_session(request)
    return {"status": "reset complete"}
