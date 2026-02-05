import os
import re
import sys
import random

DAMPING = 0.85
SAMPLES = 10000


def crawl(directory):
    """
    Читает все .html в папке corpus и строит словарь:
    страница -> множество страниц, на которые она ссылается (и которые есть в корпусе).
    """
    pages = {}

    # собираем все ссылки
    for filename in os.listdir(directory):
        if not filename.endswith(".html"):
            continue
        with open(os.path.join(directory, filename), encoding="utf8") as f:
            contents = f.read()
            links = set(re.findall(r'href="([^"]+)"', contents))
            pages[filename] = links - {filename}

    # оставляем только те ссылки, что ведут на страницы внутри корпуса
    for filename in pages:
        pages[filename] = set(link for link in pages[filename] if link in pages)

    return pages

def transition_model(corpus, page, damping_factor):
    """
    Возвращает словарь {страница: вероятность} для следующего шага серфера,
    находящегося сейчас на page.

    - С вероятностью damping_factor выбираем случайную ссылку с page
      (равновероятно среди исходящих ссылок).
    - С вероятностью 1 - damping_factor выбираем любую страницу из корпуса
      (равновероятно среди всех N страниц).
    - Если у page нет исходящих ссылок, считаем, что она
      ссылается на все страницы корпуса (включая саму себя).
    """
    pages = list(corpus.keys())
    n = len(pages)

    links = corpus.get(page, set())
    if not links or len(links) == 0:
        links = set(pages)

    prob = {}
    random_jump = (1 - damping_factor) / n
    for p in pages:
        prob[p] = random_jump

    follow_prob = damping_factor / len(links)
    for p in links:
        prob[p] += follow_prob

    # нормализуем, чтобы сумма вероятностей = 1
    s = sum(prob.values())
    for p in prob:
        prob[p] /= s

    return prob


def sample_pagerank(corpus, damping_factor, n):
    """
    Возвращает словарь {страница: оценка PageRank} как долю посещений за n выборок.

    - Первый образец: выбираем случайную страницу из корпуса.
    - Каждый следующий: используем transition_model на основе предыдущей страницы.
    - В конце нормализуем частоты в вероятности (сумма = 1).
    """
    pages = list(corpus.keys())
    counts = {p: 0 for p in pages}

    # первый визит — случайная страница
    current = random.choice(pages)
    counts[current] += 1

    # остальные n-1 шагов
    for _ in range(1, n):
        probs = transition_model(corpus, current, damping_factor)

        # случайный выбор следующей страницы по распределению probs
        r = random.random()
        cumulative = 0.0
        next_page = None
        for p in pages:
            cumulative += probs[p]
            if r <= cumulative:
                next_page = p
                break
        if next_page is None:
            next_page = pages[-1]

        counts[next_page] += 1
        current = next_page

    # переводим счётчики в вероятности
    pr = {p: counts[p] / n for p in pages}

    # нормализуем
    s = sum(pr.values())
    for p in pr:
        pr[p] /= s

    return pr


def iterate_pagerank(corpus, damping_factor):
    """
    Итеративно решает формулу PageRank до сходимости (порог 0.001).
    - Старт: всем страницам даём 1/N.
    - Для страниц без исходящих ссылок считаем, что они ведут на все страницы.
    - PR(p) = (1-d)/N + d * sum_{i->p} PR(i)/NumLinks(i)
    """
    pages = list(corpus.keys())
    n = len(pages)

    # заменяем пустые ссылки на все страницы
    fixed_corpus = {}
    for p in pages:
        out = corpus.get(p, set())
        if not out:
            fixed_corpus[p] = set(pages)
        else:
            fixed_corpus[p] = set(out)

    # создаём словарь входящих ссылок
    incoming = {p: set() for p in pages}
    for src in pages:
        for dst in fixed_corpus[src]:
            incoming[dst].add(src)

    # начальные значения
    pr = {p: 1 / n for p in pages}

    # итерации
    threshold = 0.001
    while True:
        new_pr = {}
        for p in pages:
            rank = (1 - damping_factor) / n
            s = 0.0
            for i in incoming[p]:
                s += pr[i] / len(fixed_corpus[i])
            rank += damping_factor * s
            new_pr[p] = rank

        # проверяем, насколько изменилось
        delta = max(abs(new_pr[p] - pr[p]) for p in pages)
        pr = new_pr
        if delta <= threshold:
            break

    # нормализуем
    s = sum(pr.values())
    for p in pr:
        pr[p] /= s

    return pr

def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python pagerank.py corpus")

    corpus = crawl(sys.argv[1])

    ranks = sample_pagerank(corpus, DAMPING, SAMPLES)
    print(f"PageRank Results from Sampling (n = {SAMPLES})")
    for page in sorted(ranks, key=lambda p: ranks[p], reverse=True):
        print(f"  {page}: {ranks[page]:.4f}")

    ranks = iterate_pagerank(corpus, DAMPING)
    print("PageRank Results from Iteration")
    for page in sorted(ranks, key=lambda p: ranks[p], reverse=True):
        print(f"  {page}: {ranks[page]:.4f}")


if __name__ == "__main__":
    main()