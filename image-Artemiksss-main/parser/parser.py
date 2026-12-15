import os
import time

import typing as tp
import requests
from selenium import webdriver
from selenium.webdriver.chrome.webdriver import WebDriver
from selenium.webdriver.common.by import By
from constants import URL_1, COUNT_PAGE


class Parser:
    def __init__(self, url: str):
        self.url = url
        self.driver: WebDriver = WebDriver()
        self.image_links: tp.List[str] = []

    def get_connect(self) -> None:
        new_driver: WebDriver = webdriver.Chrome()
        new_driver.get(self.url)
        self.driver = new_driver

    def open_all_page(self) -> None:
        for i in range(COUNT_PAGE):
            button = self.driver.find_element(By.CLASS_NAME, "FetchListButton-Button")
            button.click()
            time.sleep(4)
            if i % 5 == 0:
                time.sleep(10)
            print(i)
        self.driver.execute_script("window.scrollTo(0, 0);")

    def parse(self) -> None:
        self.get_connect()
        self.open_all_page()

        self.get_connect()
        self.open_all_page()

        img_tags = self.driver.find_elements(By.TAG_NAME, "img")
        for img in img_tags:
            src = img.get_attribute("src")
            if src and "avatars.mds.yandex.net" in src:
                self.image_links.append("https:" + src)
        self.save_data()

    def save_data(self) -> None:
        os.makedirs("images", exist_ok=True)

        for idx, link in enumerate(self.image_links, start=1):
            try:
                response = requests.get(link, stream=True)
                if response.status_code == 200:
                    filename = f"images/{str(idx).zfill(5)}.jpg"
                    with open(filename, "wb") as file:
                        for chunk in response.iter_content(1024):
                            file.write(chunk)
                    print(f"Image {filename} saved successfully.")
                else:
                    print(f"Failed to download image {idx}: {response.status_code}")
            except Exception as e:
                print(f"Error downloading image {idx}: {e}")


if '__main__' == __name__:
    parser = Parser(URL_1)
    parser.parse()
