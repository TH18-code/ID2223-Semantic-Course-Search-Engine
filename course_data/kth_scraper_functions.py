"""
KTH course catalogue can be seen as a tree
Page courses by school lists all of KTH's schools
Each school has a course table
Each course has a course page

I thus scrape courses by school
Which i use to access course lists for each school
Which is in turn used to get all of the course data per school
"""

import requests
from bs4 import BeautifulSoup
from urllib import parse
import json



def _extract_encoded_page_info(encoded_page_info):
    # encoded page info is a soup object
    # inspecting the source files for the page, the window.__ assignment is decoded with 
    """var t = window.__compressedApplicationStore__;
        if (null == t || "string" != typeof t)
            return e;
        var n = JSON.parse(decodeURIComponent(t));"""
    # https://docs.python.org/3/library/urllib.parse.html unqoate seems to do this for us
    # <script>window.__compressedApplicationStore__ = "%7B%22browserCo.... ";</script>
    _encoded_page_info = encoded_page_info.text[encoded_page_info.text.find("\"") + 1 :-2] # indexing based a bit on trial and error to isolate the encoded string
    # all of the info about the schools is available in the encoded page info window.__ assignemnt which the script call does
    decoded_page_info = parse.unquote(_encoded_page_info)
    decoded_page_info = json.loads(decoded_page_info)

    return decoded_page_info

def scrape_courses_by_school(url = "https://www.kth.se/student/kurser/org?l=en", timeout = None):
    """Scrape the initial courses by school page.

    Args:
        url: URL of the courses-by-school page.
        timeout: Optional, raise error if the request to the page takes longer than timeout seconds

    Returns:
        A list of all of the subdepartments dicts with keys: [code, url, name, ]
    """
    response = requests.get(url, timeout = timeout)
    soup = BeautifulSoup(response.text, "html.parser")
    encoded_page_info = soup.select_one("div.kth-content script")
    
    decoded_page_info = _extract_encoded_page_info(encoded_page_info)
    assert decoded_page_info['language'] == 'en', "Page info is not english"

    sub_dep_list = []
    for department in decoded_page_info['currentSchoolsWithDepartments']:
        for sub_dep in department['departments']:
            sub_dep_url = f"{url.split('?')[0]}/{sub_dep['code']}?l=en"
            sub_dep['url'] = sub_dep_url
            sub_dep_list.append(sub_dep)
            
    return sub_dep_list
    


    
    


def scrape_school(url, timeout = None):
    # note some of the courses don't seem to have any courses listed
    response = requests.get(url, timeout = timeout)
    soup = BeautifulSoup(response.text, "html.parser")
    encoded_page_info = soup.select_one("div.kth-content script")
    decoded_page_info = _extract_encoded_page_info(encoded_page_info)

    assert decoded_page_info['language'] == 'en', "Page info is not english"

    course_list = decoded_page_info['departmentCourses']
    if len(course_list) == 0:
        print(f'{url}: did not have any listed courses')

    for course in course_list:
        course_url = f'https://www.kth.se/student/kurser/kurs/{course['kod']}?l=en'
        course['url'] = course_url

    return course_list

def scrape_course_page(url):

    response = requests.get(url)
    pass



def main():
    school_dicts = scrape_courses_by_school()
    print(f'{len(school_dicts)} schools found')
    course_list = []
    course_codes = set()
    for i, school in enumerate(school_dicts):
        school_course_dicts = scrape_school(school['url'])
        for course in school_course_dicts:
            course_codes.add(course['kod'])
        course_list += school_course_dicts
    print(f'{len(course_codes)} num unique course codes')
    print(len(course_list))
    
if __name__ == '__main__':
    main()
