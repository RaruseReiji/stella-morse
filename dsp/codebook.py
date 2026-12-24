M=dict(zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ,.','.- -... -.-. -.. . ..-. --. .... .. .--- -.- .-.. -- -. --- .--. --.- .-. ... - ..- ...- .-- -..- -.-- --.. --..-- .-.-.-'.split()))
def encode(word):
 return '00000000'.join('0000'.join('0'.join('1' if s=='.' else '111' for s in M[c]) for c in w) for w in word.split())
def show(word,t,s=21.25):
 for c in word:
  if c==' ':t+=4/s;continue
  print(c,round(t,3),M[c],end='  ')
  t+=(len(encode(c))+4)/s
 print(round(t,3))
