const copy = document.getElementById("copy-commands");
const commands = document.getElementById("commands");

if (copy && commands && navigator.clipboard?.writeText) {
  copy.hidden = false;
  let reset;
  copy.addEventListener("click", async () => {
    clearTimeout(reset);
    try {
      await navigator.clipboard.writeText(commands.textContent);
      copy.textContent = "Copied";
    } catch {
      window.getSelection()?.selectAllChildren(commands);
      copy.textContent = "Selected · Press ⌘C to copy";
    }
    reset = setTimeout(() => { copy.textContent = "Copy commands"; }, 2800);
  });
}
