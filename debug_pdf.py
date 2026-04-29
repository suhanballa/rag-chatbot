import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader('documents/company_policy.pdf')
pages = loader.load()

print(f"Total pages: {len(pages)}\n")
for i, page in enumerate(pages):
    print(f"=== PAGE {i+1} ({len(page.page_content)} chars) ===")
    print(page.page_content)
    print()
