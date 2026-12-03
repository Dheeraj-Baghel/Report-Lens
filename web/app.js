const form = document.querySelector("#question-form");
const question = document.querySelector("#question");
const ask = document.querySelector("#ask");
const status = document.querySelector("#status");
const answer = document.querySelector("#answer");
const claims = document.querySelector("#claims");

function showStatus(message, isError = false) {
  status.textContent = message;
  status.classList.toggle("error", isError);
  status.hidden = !message;
}

function renderClaim(claim) {
  const item = document.createElement("div");
  item.className = "claim";
  const text = document.createElement("p");
  text.textContent = claim.text;
  item.append(text);

  const citations = document.createElement("ul");
  citations.className = "citations";
  for (const citation of claim.citations) {
    const entry = document.createElement("li");
    const link = document.createElement("a");
    const scope = citation.scope ? ` · ${citation.scope}` : "";
    link.textContent = `PDF page ${citation.page}${scope}`;
    link.title = citation.source;
    link.href = citation.url;
    link.target = "_blank";
    link.rel = "noopener";
    entry.append(link);
    citations.append(entry);
  }
  item.append(citations);
  return item;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = question.value.trim();
  if (!text) {
    showStatus("Enter a question first.", true);
    question.focus();
    return;
  }

  ask.disabled = true;
  answer.hidden = true;
  claims.replaceChildren();
  showStatus("Searching the report and preparing an answer…");
  try {
    const response = await fetch("/api/answer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: text }),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(typeof data.detail === "string" ? data.detail : "The question could not be submitted.");
    }
    if (data.claims.length === 0) {
      showStatus("I couldn’t find enough evidence in the retrieved passages to answer.");
      return;
    }
    claims.replaceChildren(...data.claims.map(renderClaim));
    answer.hidden = false;
    showStatus("Answer ready.");
  } catch (error) {
    showStatus(error instanceof Error ? error.message : "The request failed. Try again.", true);
  } finally {
    ask.disabled = false;
  }
});
