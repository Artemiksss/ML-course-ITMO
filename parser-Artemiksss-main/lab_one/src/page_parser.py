from lxml.html import HtmlElement
from constants import (EXPENDITURE, BRAND, MODEL, YEAR, PRICE, POWER, TRANSMISSION, COLOR, RUDDER, ENGINE, MILEAGE,
                       AD_NUMBER, GENERATION_ASSESSMENT, ALT_COLOR)


class GetDataPage:
    def __init__(self, doc: HtmlElement):
        self.doc = doc

    def get_expenditure(self) -> float:
        expenditure = self.doc.xpath(EXPENDITURE)
        if expenditure:
            expenditure_data = expenditure[0].text_content().split(', ')
            if len(expenditure_data) == 2:
                if expenditure_data[1].split(' ')[0] == "гибрид":
                    return 0.0
                else:
                    return float(expenditure_data[1].split(' ')[0])
            else:
                return 0.0
        else:
            return 0.0

    def get_brand(self) -> str:
        brand = self.doc.xpath(BRAND)
        if brand:
            if len(brand[0].text_content().split(', ')) >= 1:
                return brand[0].text_content().split(', ')[0].split(' ')[1]
            else:
                return "None"
        else:
            return "None"

    def get_model(self) -> str:
        model = self.doc.xpath(MODEL)
        if model:
            if len(model[0].text_content().split(', ')) >= 1:
                if len(model[0].text_content().split(', ')[0].split(' ')) > 2:
                    result: str = ""
                    for i in range(2, len(model[0].text_content().split(', ')[0].split(' '))):
                        result += " " + model[0].text_content().split(', ')[0].split(' ')[i]
                    return result
                else:
                    return model[0].text_content().split(', ')[0].split(' ')[2]
            else:
                return "None"
        else:
            return "None"

    def get_year(self) -> int:
        year = self.doc.xpath(YEAR)
        if year:
            if len(year[0].text_content().split(', ')) > 1:
                return year[0].text_content().split(', ')[1].split(' ')[0]
            else:
                return 0
        else:
            return 0

    def get_price(self) -> int:
        price = self.doc.xpath(PRICE)
        if price:
            return int(price[0].text_content().replace('₽', '').replace(' ', '').replace('\xa0', ''))
        else:
            return 0

    def get_power(self) -> int:
        power = self.doc.xpath(POWER)
        if power:
            return int(power[0].text_content().replace('\xa0', ' ').split(' ')[0])
        else:
            return 0

    def get_transmission(self) -> str:
        transmission = self.doc.xpath(TRANSMISSION)
        if transmission:
            return transmission[0].text_content()
        else:
            return "None"

    def get_color(self) -> str:
        color = self.doc.xpath(COLOR)
        if color:
            if len(color[0].text_content()) <= 15:
                return color[0].text_content()
            else:
                new_color = self.doc.xpath(ALT_COLOR)
                if new_color:
                    return new_color[0]
                else:
                    return "None"
        else:
            return "None"

    def get_rudder(self) -> str:
        rudder = self.doc.xpath(RUDDER)
        if rudder:
            return rudder[0].text_content()
        else:
            return "None"

    def get_engine(self) -> str:
        engine = self.doc.xpath(ENGINE)
        if engine:
            return engine[0].text_content().split(', ')[0]
        else:
            return "None"

    def get_mileage(self) -> int:
        mileage = self.doc.xpath(MILEAGE)
        if mileage:
            if mileage[0].text_content().split(', ')[0].replace('\xa0', ' ') == "новый автомобиль":
                return 0
            else:
                return int(mileage[0].text_content().split(', ')[0].replace('\xa0', ' ')
                           .replace(' ', '').replace('км', ''))
        else:
            return 0

    def get_ad_number(self) -> int:
        ad_number = self.doc.xpath(AD_NUMBER)
        if ad_number:
            if len(ad_number[0].text_content().split(' ')) >= 2:
                return int(ad_number[0].text_content().split(' ')[1])
            else:
                return 0
        else:
            return 0

    def get_generation_assessment(self) -> float:
        generation_assessment = self.doc.xpath(GENERATION_ASSESSMENT)
        if generation_assessment:
            return float(generation_assessment[0])
        else:
            return 0.0
