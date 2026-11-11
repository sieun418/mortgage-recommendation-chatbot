// innerHTML에 넣는 텍스트(DB·LLM 출력)를 HTML로 해석되지 않게 이스케이프
function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

// 금리 표시: 서버가 만든 rate_range를 우선 사용 (금리 미기재·다른 금리유형 기준 안내 포함)
function formatRate(r) {
  if (r.rate_range) return r.rate_range;
  if (r.rate_min != null && r.rate_max != null) return `${r.rate_min}% ~ ${r.rate_max}%`;
  return "금리 정보 없음";
}

// DOM 로드 후 실행
document.addEventListener("DOMContentLoaded", async () => {

  // JSON 불러오기
  const rawData = JSON.parse(localStorage.getItem("loan_result") || "{}");
  const rawProducts = rawData.recommendations || [];

  // 방어 코드: 데이터가 없으면 종료
  if (!rawProducts.length) {
    console.error("추천 상품 데이터가 없습니다:", rawData);
    document.getElementById("productCount").innerText = "추천 상품이 없습니다.";
    return;
  }

  // JSON 구조 변환
  const products = rawProducts.map(r => ({
    bankName: r.bank,
    productName: r.product,
    termYears: r.term_years,
    minRate: r.rate_min,
    maxRate: r.rate_max,
    rateText: formatRate(r),
    estimatedMonthlyPayment: r.estimated_monthly_payment,
    estimatedDSR: r.estimated_dsr,
    maxLimit: r.max_possible_loan,
    score: r.score,
    description: r.why,
    requiredDocuments: r.documents_required, // 필수서류 포함
    recommended: true
  }));

  // 상품 개수 표시
  document.getElementById("productCount").innerText =
    `고객님께 딱 맞는 상품 ${products.length}개를 찾았어요`;

  const list = document.getElementById("productList");

  // 카드 생성
  products.forEach((r, idx) => {
    // 카드 클릭 시 저장할 객체
    const cardData = {
      bankName: r.bankName,
      productName: r.productName,
      termYears: r.termYears,
      minRate: r.minRate,
      maxRate: r.maxRate,
      rateText: r.rateText,
      estimatedMonthlyPayment: r.estimatedMonthlyPayment,
      estimatedDSR: r.estimatedDSR,
      maxLimit: r.maxLimit,
      score: r.score,
      description: r.description,
      requiredDocuments: r.requiredDocuments, // 필수서류 확실히 포함
      recommended: r.recommended
    };

    const card = document.createElement("div");
    card.className = `product-card fade-up ${r.recommended ? "recommend" : ""}`;
    card.style.animationDelay = `${idx * 0.1}s`;

    card.innerHTML = `
      <div class="bank-row">
        <div class="bank-name">${escapeHtml(r.bankName)}</div>
        ${r.recommended ? `<span class="badge">추천</span>` : ""}
      </div>

      <div class="product-name">${escapeHtml(r.productName)}</div>

      <div class="info-row">
        <div class="rate-section">
          <p class="label">예상 금리</p>
          <p class="rate-value">${escapeHtml(r.rateText)}</p>
        </div>

        <div class="limit-section">
          <p class="label">최대 한도</p>
          <p class="limit-value">${r.maxLimit != null ? (r.maxLimit / 100000000).toFixed(1) + "억" : "정보 없음"}</p>
        </div>
      </div>
    `;

    // 클릭 시 필수서류 포함한 cardData를 저장
    card.addEventListener("click", () => {
      localStorage.setItem("selected_product", JSON.stringify(cardData));
      window.location.href = "/product_detail";
    });

    list.appendChild(card);
  });
});
