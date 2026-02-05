import csv
import itertools
import sys

PROBS = {

    # Prior probabilities for having gene copies (if parents unknown)
    "gene": {
        2: 0.01,
        1: 0.03,
        0: 0.96
    },

    # Probability of exhibiting the trait, conditional on number of gene copies
    "trait": {
        2: {
            True: 0.65,
            False: 0.35
        },
        1: {
            True: 0.56,
            False: 0.44
        },
        0: {
            True: 0.01,
            False: 0.99
        }
    },

    # Probability a gene mutates when passed from parent to child
    "mutation": 0.01
}


def main():
    # Проверка аргументов командной строки
    if len(sys.argv) != 2:
        sys.exit("Usage: python heredity.py data.csv")
    people = load_data(sys.argv[1])

    # Инициализируем нулями распределения вероятностей
    probabilities = {
        person: {
            "gene": {2: 0, 1: 0, 0: 0},
            "trait": {True: 0, False: 0}
        }
        for person in people
    }

    # Перебираем все возможные подмножества людей, у которых наблюдается признак
    names = set(people)
    for have_trait in powerset(names):

        # Пропускаем варианты, противоречащие известным данным
        fails_evidence = any(
            (people[person]["trait"] is not None) and
            (people[person]["trait"] != (person in have_trait))
            for person in names
        )
        if fails_evidence:
            continue

        # Для каждого разбиения на one_gene / two_genes считаем совместную вероятность
        for one_gene in powerset(names):
            for two_genes in powerset(names - one_gene):

                # Нельзя, чтобы у одного и того же человека было и 1, и 2 копии
                if one_gene & two_genes:
                    continue

                p = joint_probability(people, one_gene, two_genes, have_trait)
                update(probabilities, one_gene, two_genes, have_trait, p)

    # Нормализуем, чтобы суммы были = 1
    normalize(probabilities)

    # Печатаем результат
    for person in people:
        print(f"{person}:")
        for field in probabilities[person]:
            print(f"  {field.capitalize()}:")
            for value in probabilities[person][field]:
                p = probabilities[person][field][value]
                print(f"    {value}: {p:.4f}")


def load_data(filename):
    """
    Загружает файл CSV и возвращает словарь people:
    name -> {"name", "mother", "father", "trait"}
    """
    data = dict()
    with open(filename) as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row["name"]
            data[name] = {
                "name": name,
                "mother": row["mother"] or None,
                "father": row["father"] or None,
                "trait": (True if row["trait"] == "1"
                          else False if row["trait"] == "0"
                          else None)
            }
    return data


def powerset(s):
    """
    Возвращает список всех подмножеств множества s.
    """
    s = list(s)
    return [
        set(combo) for r in range(len(s) + 1)
        for combo in itertools.combinations(s, r)
    ]


def joint_probability(people, one_gene, two_genes, have_trait):
    """
    Возвращает совместную вероятность для конкретной конфигурации:
    - у кого 0/1/2 копии гена,
    - кто проявляет признак (have_trait).
    """
    prob = 1.0

    for person in people:
        # Сколько копий гена у этого человека
        if person in two_genes:
            g = 2
        elif person in one_gene:
            g = 1
        else:
            g = 0

        trait = (person in have_trait)

        mother = people[person]["mother"]
        father = people[person]["father"]

        # Вероятность такого количества копий гена
        if mother is None and father is None:
            # Нет данных о родителях — используем priors
            gene_p = PROBS["gene"][g]
        else:
            # Есть родители — считаем от них
            def pass_prob(parent):
                """Вероятность, что родитель передаст мутированный ген ребёнку.
                """
                # Сколько копий у родителя
                if parent in two_genes:
                    # Почти всегда передаст (1 - мутация)
                    return 1 - PROBS["mutation"]
                elif parent in one_gene:
                    # 50% передаст
                    return 0.5
                else:
                    # 0 копий — только через мутацию
                    return PROBS["mutation"]

            pm = pass_prob(mother)
            pf = pass_prob(father)

            if g == 2:
                gene_p = pm * pf
            elif g == 1:
                gene_p = pm * (1 - pf) + (1 - pm) * pf
            else:  # g == 0
                gene_p = (1 - pm) * (1 - pf)

        # Вероятность проявления признака при данном количестве генов
        trait_p = PROBS["trait"][g][trait]

        # Умножаем в общую совместную вероятность
        prob *= gene_p * trait_p

    return prob


def update(probabilities, one_gene, two_genes, have_trait, p):
    """
    Добавляет вероятность p в распределения:
    - probabilities[person]["gene"][g] и
    - probabilities[person]["trait"][t]
    для каждого person.
    """
    for person in probabilities:
        if person in two_genes:
            g = 2
        elif person in one_gene:
            g = 1
        else:
            g = 0

        t = (person in have_trait)

        probabilities[person]["gene"][g] += p
        probabilities[person]["trait"][t] += p


def normalize(probabilities):
    """
    Нормализует распределения так, чтобы суммы по каждому человеку были 1.
    """
    for person in probabilities:
        # Нормализуем распределение по генам
        gene_sum = sum(probabilities[person]["gene"].values())
        if gene_sum != 0:
            for g in probabilities[person]["gene"]:
                probabilities[person]["gene"][g] /= gene_sum

        # Нормализуем распределение по признаку
        trait_sum = sum(probabilities[person]["trait"].values())
        if trait_sum != 0:
            for t in probabilities[person]["trait"]:
                probabilities[person]["trait"][t] /= trait_sum


if __name__ == "__main__":
    main()