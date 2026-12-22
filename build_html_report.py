"""
Converts PROJECT_REPORT.md into a publication-grade HTML research document.
Includes:
- Full Markdown conversion with tables and fenced code.
- MathJax 3 LaTeX equation rendering.
- Relative image paths so all 16 figures render in any browser.
- Modern IEEE/Nature journal typography and print CSS for 1-click PDF export.
"""

import os
import re
import markdown

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MD_PATH = os.path.join(BASE_DIR, "PROJECT_REPORT.md")
HTML_PATH = os.path.join(BASE_DIR, "PROJECT_REPORT.html")

with open(MD_PATH, "r", encoding="utf-8") as f:
    md_text = f.read()

# Replace absolute file paths with clean relative paths for web rendering
md_clean = re.sub(r'(?:file:///)?c:/Users/Hp/OneDrive/Desktop/(?:PROJECTS/)?5G/figures/', 'figures/', md_text, flags=re.IGNORECASE)

# Convert Markdown to HTML
html_body = markdown.markdown(md_clean, extensions=['tables', 'fenced_code', 'nl2br'])

# Wrap in a modern scientific paper layout
full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Spatio-Temporal Coordinated Congestion Relief (ST-CoRe) - 5G Research Report</title>

<!-- MathJax for KaTeX/LaTeX Math Rendering -->
<script>
window.MathJax = {{
  tex: {{
    inlineMath: [['$', '$'], ['\\\\(', '\\\\)']],
    displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']],
    processEscapes: true
  }},
  options: {{
    skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code']
  }}
}};
</script>
<script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>

<style>
:root {{
  --primary: #1a56db;
  --primary-dark: #1e40af;
  --text: #1f2937;
  --text-muted: #4b5563;
  --bg: #f9fafb;
  --surface: #ffffff;
  --border: #e5e7eb;
  --accent: #059669;
  --danger: #dc2626;
}}

* {{
  box-sizing: border-box;
}}

body {{
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  line-height: 1.7;
  color: var(--text);
  background-color: var(--bg);
  margin: 0;
  padding: 0;
}}

.top-nav {{
  background: #ffffff;
  border-bottom: 1px solid var(--border);
  padding: 14px 32px;
  position: sticky;
  top: 0;
  z-index: 100;
  display: flex;
  justify-content: space-between;
  align-items: center;
  box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}}

.brand {{
  font-weight: 700;
  font-size: 16px;
  color: var(--primary-dark);
  display: flex;
  align-items: center;
  gap: 8px;
}}

.print-btn {{
  background-color: var(--primary);
  color: #ffffff;
  border: none;
  padding: 8px 16px;
  border-radius: 6px;
  font-weight: 600;
  cursor: pointer;
  font-size: 13px;
  transition: background 0.2s;
}}

.print-btn:hover {{
  background-color: var(--primary-dark);
}}

.container {{
  max-width: 1000px;
  margin: 36px auto;
  padding: 48px;
  background: var(--surface);
  border-radius: 12px;
  box-shadow: 0 4px 20px rgba(0,0,0,0.05);
  border: 1px solid var(--border);
}}

h1 {{
  font-size: 28px;
  font-weight: 800;
  color: #111827;
  border-bottom: 2px solid var(--primary);
  padding-bottom: 12px;
  margin-top: 0;
  line-height: 1.3;
}}

h2 {{
  font-size: 21px;
  font-weight: 700;
  color: #1e3a8a;
  border-bottom: 1px solid var(--border);
  padding-bottom: 8px;
  margin-top: 40px;
}}

h3 {{
  font-size: 17px;
  font-weight: 600;
  color: #1f2937;
  margin-top: 28px;
}}

p, li {{
  font-size: 15px;
  color: #374151;
}}

ul, ol {{
  padding-left: 24px;
}}

li {{
  margin-bottom: 6px;
}}

/* Table Styling */
table {{
  width: 100%;
  border-collapse: collapse;
  margin: 24px 0;
  font-size: 14px;
  background: #ffffff;
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow: hidden;
  box-shadow: 0 1px 3px rgba(0,0,0,0.02);
}}

th {{
  background-color: #f1f5f9;
  color: #0f172a;
  font-weight: 600;
  text-align: left;
  padding: 12px 14px;
  border: 1px solid #cbd5e1;
}}

td {{
  padding: 10px 14px;
  border: 1px solid #e2e8f0;
  color: #334155;
}}

tr:nth-child(even) {{
  background-color: #f8fafc;
}}

tr:hover {{
  background-color: #f1f5f9;
}}

/* Code & Pre Blocks */
code {{
  font-family: "Consolas", "Courier New", monospace;
  font-size: 13px;
  background-color: #f1f5f9;
  color: #0f172a;
  padding: 2px 6px;
  border-radius: 4px;
  border: 1px solid #e2e8f0;
}}

pre {{
  background-color: #0f172a;
  color: #e2e8f0;
  padding: 20px;
  border-radius: 8px;
  overflow-x: auto;
  font-family: "Consolas", monospace;
  font-size: 13px;
  line-height: 1.5;
  margin: 20px 0;
}}

pre code {{
  background: transparent;
  color: inherit;
  border: none;
  padding: 0;
}}

/* Image & Figure Presentation */
img {{
  display: block;
  max-width: 100%;
  height: auto;
  margin: 20px auto;
  border-radius: 8px;
  border: 1px solid #cbd5e1;
  box-shadow: 0 4px 12px rgba(0,0,0,0.08);
}}

blockquote {{
  border-left: 4px solid var(--primary);
  background-color: #eff6ff;
  color: #1e40af;
  margin: 20px 0;
  padding: 14px 20px;
  border-radius: 0 8px 8px 0;
  font-size: 14px;
}}

hr {{
  border: none;
  border-top: 1px solid var(--border);
  margin: 36px 0;
}}

.badge {{
  display: inline-block;
  padding: 3px 8px;
  border-radius: 12px;
  font-size: 12px;
  font-weight: 600;
  background-color: #dbeafe;
  color: #1e40af;
}}

@media print {{
  body {{
    background: #ffffff;
  }}
  .top-nav {{
    display: none;
  }}
  .container {{
    max-width: 100%;
    margin: 0;
    padding: 0;
    box-shadow: none;
    border: none;
  }}
  img {{
    max-height: 400px;
    page-break-inside: avoid;
  }}
  table, pre {{
    page-break-inside: avoid;
  }}
}}
</style>
</head>
<body>

<div class="top-nav">
  <div class="brand">
    <span>📡</span> 5G Network AI Research — <strong>ST-CoRe Technical Report</strong>
  </div>
  <button class="print-btn" onclick="window.print()">🖨️ Print / Save as PDF</button>
</div>

<div class="container">
{html_body}
</div>

</body>
</html>
"""

with open(HTML_PATH, "w", encoding="utf-8") as f:
    f.write(full_html)

print(f"[SUCCESS] Generated publication-grade HTML: {HTML_PATH}")
print(f"[+] Total Size: {len(full_html)} bytes")
