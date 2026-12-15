import re
import time

import typing as tp
import pandas as pd
from selenium import webdriver
from selenium.webdriver.chrome.webdriver import WebDriver
from selenium.webdriver.common.by import By
from constants import URL, COUNT_PAGE


class Parser:
    def __init__(self, url: str):
        self.url = url
        self.driver: WebDriver = WebDriver()

    def get_connect(self) -> None:
        new_driver: WebDriver = webdriver.Chrome()
        new_driver.get(self.url)
        self.driver = new_driver

    def open_all_page(self) -> None:
        for i in range(COUNT_PAGE):
            button = self.driver.find_element(By.CLASS_NAME, "ReviewMoreButton")
            button.click()
            time.sleep(4)
            if i % 5 == 0:
                time.sleep(10)
            print(i)
        self.driver.execute_script("window.scrollTo(0, 0);")

    def parse(self) -> None:
        self.get_connect()
        self.open_all_page()
        button = self.driver.find_elements(By.XPATH, "//span[contains(text(), 'Читать ещё')]")
        for button in button:
            self.driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", button)
            if button.is_displayed() and button.is_enabled():
                button.click()
                time.sleep(1)
            else:
                print("Кнопка недоступна для клика.")

        user_names = self.driver.find_elements(By.CLASS_NAME, "ReviewAuthor-Name")
        date_publication = self.driver.find_elements(By.CLASS_NAME, "Review-Date")
        review_texts = self.driver.find_elements(By.CLASS_NAME, "Review-Text")
        rating_elements = self.driver.find_elements(By.CLASS_NAME, "Review-Rating")
        ratings = [int(element.get_attribute("aria-label").split(' ')[1]) for element in rating_elements]
        advantages = []
        disadvantages = []
        comment = []
        pattern = (r"(?:Достоинства:\s*(.*?)(?=(\n\nНедостатки:|\n\nКомментарий:|$)))?"
                   r"(?:\n\nНедостатки:\s*(.*?)(?=(\n\nКомментарий:|$)))?"
                   r"(?:\n\nКомментарий:\s*(.*))?")

        for review_text in review_texts:
            match = re.search(pattern, review_text.text, re.DOTALL)

            if match:
                advantages.append(match.group(1).strip() if match.group(1) else "")
                disadvantages.append(match.group(3).strip() if match.group(3) else "")
                comment.append(match.group(5).strip() if match.group(5) else "")
            else:
                advantages.append("")
                disadvantages.append("")
                comment.append("")

        self.save_data(user_names, date_publication, advantages, disadvantages, comment, ratings)

    @staticmethod
    def save_data(user_names: list[tp.Any], date_publication: list[tp.Any], advantages: list[tp.Any],
                  disadvantages: list[tp.Any], comment: list[tp.Any], ratings: list[tp.Any]) -> None:
        data = {
            "User Name": [user.text for user in user_names],
            "Date of Publication": [date.text for date in date_publication],
            "Advantages": advantages,
            "Disadvantages": disadvantages,
            "Comment": comment,
            "Rating": ratings,
        }

        df = pd.DataFrame(data)

        df.to_csv("reviews.csv", index=False)


if '__main__' == __name__:
    parser = Parser(URL)
    parser.parse()
