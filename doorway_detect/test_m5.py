from requests_html import HTMLSession
import json
import nest_asyncio

nest_asyncio.apply()
session =  HTMLSession()
r = session.get('http://10.254.239.1/')
print(r.status_code)

try:
    while True:
        r.html.render(sleep=1, keep_page=True, scrolldown=1)
        data = r.html.find('#func-result-pre')
        for item in data:
            data_text = item.text
            try:
                data_dict = json.loads(data_text)
            except:
                print('Nothing detected')
                continue
            obj = data_dict['obj']
            for detail in obj:
                detail_type = detail['type']
                print(detail_type)
except KeyboardInterrupt:
    print('Interrupted')
    pass