from pathlib import Path

text = Path(__file__).with_name('sample.txt').read_text(encoding='utf-8')
chars = sorted(set(text))
print(len(text), 'characters')
print(len(chars), 'unique characters')
print(chars)
