from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import json
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
import os
import math

from rec_product_logic_conv_F import UserInput, run_recommender, RecOutput
from fastapi.encoders import jsonable_encoder
from rec_product_logic_conv_F import invoke_chain

app = FastAPI()

# CORS 허용
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# templates / static 연결
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")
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
# 입력 저장용 전역 dict
# ---------------------------
# user_inputs: 브라우저에서 입력한 모든 값을 임시 저장
user_inputs: dict = {}

# ---------------------------
# 추천 결과 캐시
# ---------------------------
# recommender_cache의 최종 설계:
# - input: 마지막으로 추천을 계산할 때 사용된 user_input (dict)
# - result: run_recommender가 반환한 전체 결과 (dict 또는 RecOutput을 dict로 변환한 것)
# - recommendations: result["recommendations"]에 해당하는 리스트 (LLM tool_output용)
recommender_cache: dict = {
    "input": {},
    "result": None,
    "recommendations": [],
}


# ---------------------------
# 페이지 렌더링
# ---------------------------
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    # 첫 접속 시마다 user_input 및 캐시 초기화
    await reset_user_input()
    return templates.TemplateResponse("banner.html", {"request": request})


@app.get("/page1", response_class=HTMLResponse)
async def page1(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/page2", response_class=HTMLResponse)
async def page2(request: Request):
    return templates.TemplateResponse("page2.html", {"request": request})


@app.get("/page3", response_class=HTMLResponse)
async def page3(request: Request):
    return templates.TemplateResponse("page3.html", {"request": request})


@app.get("/loan_analysis", response_class=HTMLResponse)
def analysis_page(request: Request):
    return templates.TemplateResponse(
        "loan_analysis.html",
        {"request": request},
    )


@app.get("/loan_products", response_class=HTMLResponse)
def loan_products_page(request: Request):
    return templates.TemplateResponse(
        "loan_products.html",
        {"request": request},
    )


@app.get("/product_detail", response_class=HTMLResponse)
async def product_detail(request: Request):
    return templates.TemplateResponse(
        "product_detail.html",
        {"request": request},
    )


# ---------------------------
# API (각 페이지 POST)
# ---------------------------
@app.post("/api/page1")
async def api_page1(data: Page1Data):
    # page1 입력을 공통 user_inputs에 적재
    user_inputs["desired_loan_amount"] = data.loanAmount
    user_inputs["loan_term_years"] = data.repaymentPeriod
    user_inputs["rate_type"] = data.rateType
    print("현재 누적 데이터 (page1):", user_inputs)
    save_json()
    return JSONResponse({"status": "ok"})


@app.post("/api/page2")
async def api_page2(data: Page2Data):
    user_inputs["house_price"] = data.housePrice
    user_inputs["house_address"] = data.houseAddress
    user_inputs["property_type"] = data.collateralType
    print("현재 누적 데이터 (page2):", user_inputs)
    save_json()
    return JSONResponse({"status": "ok"})


@app.post("/api/page3")
async def api_page3(data: Page3Data):
    user_inputs["annual_income"] = data.income
    user_inputs["house_owned"] = data.housingCount
    user_inputs["is_first_homebuyer"] = data.firstHome
    print("현재 누적 데이터 (page3):", user_inputs)
    save_json()
    return JSONResponse({"status": "ok"})


# ---------------------------
# 추천 API
# ---------------------------
@app.get("/api/recommendations")
def api_recommendations():
    """
    1) user_input.json을 읽어서 추천 계산
    2) 입력이 이전과 같으면 캐시된 결과를 사용
    3) 추천 리스트를 LangChain 메모리에 tool_output으로 전달
    """
    rec_result = compute_recommendations()

    # ---- LangChain 메모리 연동 ----
    # 가장 최신 추천 리스트
    recommendations = rec_result.get("recommendations", []) if rec_result else []

    if recommendations:
        # 추천이 1개 이상일 때만 메모리에 저장
        invoke_chain(tool_output=recommendations)
    else:
        # 추천이 0개일 경우: 별도 메시지를 메모리에 넣고 싶다면
        # rec_product_logic_conv_F에 헬퍼 함수를 추가해서 호출하면 됨.
        pass

    # ---- JSON 직렬화 + NaN/Infinity 방어 ----
    safe_result = jsonable_encoder(rec_result) if rec_result is not None else {}

    for rec in safe_result.get("recommendations", []):
        for key in ["rate_min", "rate_max", "max_possible_loan"]:
            value = rec.get(key, 0)
            if (
                value is None
                or not isinstance(value, (int, float))
                or math.isnan(value)
                or math.isinf(value)
            ):
                rec[key] = 0  # 안전하게 0으로 치환

    return JSONResponse(content=safe_result)


# ---------------------------
# 챗봇 API
# ---------------------------
@app.post("/api/chat")
async def chat(req: ChatRequest):
    """
    1) 사용자의 자연어 질문 수신
    2) 가장 최신 추천 리스트(recommender_cache["recommendations"])를 tool_output으로 전달
    3) LangChain 체인에서 대답 생성
    """
    user_msg = req.message

    # 가장 최근 추천 결과를 tool_output으로 넘김 (없으면 빈 리스트)
    tool_output = recommender_cache.get("recommendations", []) or None

    result = invoke_chain(question=user_msg, tool_output=tool_output)

    # result 객체 구조에 따라 content 접근
    reply_text = getattr(result, "content", str(result))

    return {"reply": reply_text}


# ---------------------------
# JSON 저장/로드 유틸
# ---------------------------
def save_json():
    with open("user_input.json", "w", encoding="utf-8") as f:
        json.dump(user_inputs, f, ensure_ascii=False, indent=2)


def load_user_input() -> dict:
    try:
        with open("user_input.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def json_to_user_input(data: dict) -> UserInput:
    """
    만약 run_recommender가 UserInput 타입을 직접 받도록 설계되어 있다면
    이 함수로 dict -> UserInput 변환해서 넘기는 용도로 사용 가능.
    (현재는 사용하지 않지만, 추후 확장용)
    """
    return UserInput(
        purpose=data.get("purpose", "기타"),
        annual_income=int(data.get("monthlyIncome", 0)),
        employment=data.get("employment", "기타"),
        houses_owned={"무주택": 0, "1주택": 1, "다주택": 2}.get(
            data.get("housingStatus"), 0
        ),
    )


# ---------------------------
# 추천 계산 & 캐시 로직
# ---------------------------
def compute_recommendations(force: bool = False):
    """
    1) user_input.json에서 현재 입력 로드
    2) 이전에 계산했던 입력(recommender_cache["input"])과 비교
    3) 달라졌으면 run_recommender 호출 후 캐시 갱신
    4) 같으면 캐시된 result 재사용
    """
    global recommender_cache

    user_data = load_user_input()
    print("compute_recommendations() - 현재 user_data:", user_data)

    prev_input = recommender_cache.get("input")

    # 입력이 동일하고, 강제 재계산이 아니면 캐시 사용
    if not force and prev_input and user_data == prev_input:
        print("입력이 동일하여 이전 추천 결과 사용 (캐시 히트)")
        rec_result = recommender_cache.get("result")
        if rec_result is not None:
            return rec_result

    # 여기까지 왔다는 건:
    # - 첫 호출이거나
    # - 입력이 달라졌거나
    # - 캐시가 비어 있거나
    print("사용자 입력이 변경되었거나 캐시가 없어 추천 재계산")
    rec_result = run_recommender(user_data)

    # rec_result가 pydantic 모델이라면 dict로 변환 필요할 수 있음
    # (run_recommender 내부 구현에 따라 조정)
    if isinstance(rec_result, RecOutput):
        rec_result = rec_result.dict()

    recommendations = rec_result.get("recommendations", []) if rec_result else []

    # 캐시 갱신
    recommender_cache["input"] = user_data
    recommender_cache["result"] = rec_result
    recommender_cache["recommendations"] = recommendations

    return rec_result


# ----------------------------
# user_input + 캐시 리셋 API
# ----------------------------
@app.get("/reset-user-input")
async def reset_user_input():
    """
    user_input.json + 서버 메모리 캐시(user_inputs, recommender_cache) 초기화
    """
    global user_inputs, recommender_cache
    try:
        # 1) 서버 메모리(dict) 초기화
        user_inputs = {}
        recommender_cache = {
            "input": {},
            "result": None,
            "recommendations": [],
        }

        # 2) 파일 초기화
        with open("user_input.json", "w", encoding="utf-8") as f:
            f.write("{}")

        # 3) (선택) LangChain 메모리까지 비우고 싶으면 rec_product_logic_conv_F에
        #    clear_memory() 같은 함수 하나 만들어서 여기서 호출하면 됨.
        # from rec_product_logic_conv_F import clear_memory
        # clear_memory()

        return {"status": "reset complete"}
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)},
        )
