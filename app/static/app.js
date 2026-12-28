// The page only calls the API and writes text: textContent everywhere, never innerHTML,
// so text from a document or a question can never become markup.
"use strict";

const byId = (id) => document.getElementById(id);

function showMode(mode) {
  byId("mode").textContent = mode;
  byId("mode").dataset.mode = mode;
}

function showStatus(text) {
  byId("status").textContent = text;
}

function clearResult() {
  byId("result").hidden = true;
  byId("answer").textContent = "";
  byId("sources").replaceChildren();
}

function showResult(result) {
  byId("answer").textContent = result.answer;

  const items = result.citations.map((citation) => {
    const item = document.createElement("li");
    item.textContent = `${citation.title} (${citation.id})`;
    return item;
  });
  byId("sources").replaceChildren(...items);

  if (items.length === 0) {
    const item = document.createElement("li");
    item.textContent = "None";
    byId("sources").append(item);
  }

  showMode(result.mode);
  byId("result").hidden = false;
}

async function loadUsers() {
  const users = await (await fetch("/api/users")).json();

  for (const user of users) {
    const option = document.createElement("option");
    option.value = user.id;
    option.textContent = `${user.name}, ${user.title} (${user.roles.join(", ")})`;
    byId("user").append(option);
  }
}

async function loadMode() {
  const health = await (await fetch("/health")).json();
  showMode(health.mode);
}

async function ask(event) {
  event.preventDefault();
  clearResult();
  showStatus("Searching the documents available to this user...");
  byId("ask").querySelector("button").disabled = true;

  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-User-Id": byId("user").value },
      body: JSON.stringify({ question: byId("question").value }),
    });
    const body = await response.json();

    if (response.ok) {
      showStatus("");
      showResult(body);
    } else {
      showStatus(body.error.message);
    }
  } catch {
    showStatus("The service could not be reached.");
  } finally {
    byId("ask").querySelector("button").disabled = false;
  }
}

byId("ask").addEventListener("submit", ask);
byId("user").addEventListener("change", clearResult);
loadUsers().catch(() => showStatus("Could not load the users."));
loadMode().catch(() => showMode("unknown"));
