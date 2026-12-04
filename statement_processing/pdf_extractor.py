import pymupdf


def extract_pdf_text(pdf_path):
    extracted_pages = []

    document = pymupdf.open(pdf_path)

    try:
        for page_number, page in enumerate(document, start=1):
            page_text = page.get_text("text")

            extracted_pages.append({
                "page_number": page_number,
                "text": page_text
            })

    finally:
        document.close()

    return extracted_pages