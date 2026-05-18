
import docx

def read_docx(file_path):
    doc = docx.Document(file_path)
    full_text = []
    for para in doc.paragraphs:
        full_text.append(para.text)
    return '\n'.join(full_text)

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        text = read_docx(sys.argv[1])
        with open("scratch/edd_v2.md", "w", encoding="utf-8") as f:
            f.write(text)
    else:
        print("Usage: python extract_docx.py <file_path>")
