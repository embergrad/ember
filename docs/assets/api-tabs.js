// A link to a specific language takes precedence over the saved tab choice.
function showApiTarget() {
  const target = document.getElementById(location.hash.slice(1));
  const block = target?.closest(".tabbed-block");
  if (!block || !block.querySelector(".view-source")) return;

  const tabs = block.closest(".tabbed-set");
  const index = Array.from(block.parentElement.children).indexOf(block);
  const inputs = tabs.querySelectorAll(":scope > input");
  if (!inputs[index].checked) inputs[index].click();
  if (target.classList.contains("view-source")) window.scrollTo(0, 0);
  else target.scrollIntoView();
}

window.addEventListener("load", showApiTarget);
window.addEventListener("hashchange", showApiTarget);
