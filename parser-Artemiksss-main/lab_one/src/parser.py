import random
import lxml.html as html
import requests
from pandas import DataFrame, concat
from lab_one.src.page_parser import GetDataPage
import time
from concurrent.futures import ThreadPoolExecutor
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from constants import USER_AGENTS, PAGE_HREF, FIRST_PART_MAIN_DOMAIN, SECOND_PART_MAIN_DOMAIN


def requests_retry_session(retries=5, backoff_factor=0.3, status_force_list=(429, 500, 502, 503, 504), session=None):
    session = session or requests.Session()
    retry = Retry(
        total=retries,
        read=retries,
        connect=retries,
        backoff_factor=backoff_factor,
        status_forcelist=status_force_list,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount('http://', adapter)
    session.mount('https://', adapter)
    return session


def fetch_page(url):
    headers = {
        'User-Agent': random.choice(USER_AGENTS)
    }
    session = requests_retry_session()

    for attempt in range(5):
        try:
            response = session.get(url, headers=headers)
            response.raise_for_status()

            if response.status_code == 429:
                retry_after = int(response.headers.get("Retry-After", 60))
                print(f"Слишком много запросов для {url}, ожидание {retry_after} секунд...")
                time.sleep(retry_after)
                continue

            time.sleep(random.uniform(2, 5))
            return html.fromstring(response.content)
        except requests.exceptions.RequestException as e:
            print(f"Ошибка запроса для {url}: {e}")
            time.sleep(random.uniform(10, 20))
            break
    return None


def parse_card(div):
    page_doc = fetch_page(div)
    if page_doc is not None:
        get_data = GetDataPage(page_doc)
        return {
            'Brand': get_data.get_brand(),
            'Model': get_data.get_model(),
            'Year': get_data.get_year(),
            'Price': get_data.get_price(),
            'Power': get_data.get_power(),
            'Transmission': get_data.get_transmission(),
            'Expenditure': get_data.get_expenditure(),
            'Color': get_data.get_color(),
            'Rudder': get_data.get_rudder(),
            'Engine': get_data.get_engine(),
            'Mileage': get_data.get_mileage(),
            'Ad_number': get_data.get_ad_number(),
            'Generation assessment': get_data.get_generation_assessment()
        }
    return None


def parse_page(main_domain_stat):
    response = fetch_page(main_domain_stat)
    if response is not None:
        card_list = response.xpath(PAGE_HREF)
        return card_list
    return []


def main():
    df = DataFrame(columns=[
        'Brand', 'Model', 'Year', 'Price', 'Power', 'Transmission',
        'Expenditure', 'Color', 'Rudder', 'Engine', 'Mileage',
        'Ad_number', 'Generation assessment'
    ])

    with ThreadPoolExecutor(max_workers=5) as executor:
        for i in range(1, 100):
            if i == 1:
                main_domain_stat = FIRST_PART_MAIN_DOMAIN + SECOND_PART_MAIN_DOMAIN
            else:
                main_domain_stat = FIRST_PART_MAIN_DOMAIN + "/page" + str(i) + SECOND_PART_MAIN_DOMAIN

            card_list = parse_page(main_domain_stat)
            results = list(executor.map(parse_card, card_list))
            valid_results = [result for result in results if result is not None]
            if valid_results:
                temp_df = DataFrame(valid_results)
                df = concat([df, temp_df], ignore_index=True)
                df.to_csv('new.csv', index=False)
                print(f"Данные после страницы {i} сохранены!")

    print("Парсинг завершен. Финальные данные:")
    print(df)


if __name__ == '__main__':
    main()
