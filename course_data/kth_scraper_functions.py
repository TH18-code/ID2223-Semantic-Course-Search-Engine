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
import re
from html import unescape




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

def scrape_course_page(url, timeout = None):

    def _select_syllabus(syl_list): # AI disclaimer: i generated this helper funciton with codex based on specific instructions
        return max(
            syl_list,
            key=lambda syl: (syl['course_valid_from']['year'],
                             syl['course_valid_from']['semesterNumber']),
            default=None,
        )

    def _summarize_course(course_data, syl):
        # AI disclaimer: I used codex for this helper function as it is not central to my learning outcomes how to generate a large dict. The function was generated based on specific instructions
        # I have also made direct edits in this function since it was generated

        def clean_text(value):
            if value is None:
                return ''
            text = str(value)
            if '<' in text:
                soup = BeautifulSoup(text, 'html.parser')
                for tag in soup.find_all(['p', 'li', 'br', 'div']):
                    tag.append('\n')
                text = soup.get_text()
            else:
                text = unescape(text)
            lines = [' '.join(line.split()) for line in text.splitlines()]
            text = '\n'.join(filter(None, lines))
            return '' if text in ('No information inserted', 'This course does not belong to any Main field of study.') else text

        def semester_label(year, number):
            term = {1: 'Spring', 2: 'Autumn'}.get(number)
            return f'{term} {year}' if term and year else ''

        info = course_data['courseInfo']
        syl = syl or {}
        credits_match = re.search(r'\d+(?:[.,]\d+)?', clean_text(info.get('course_credits_label')))
        grade_scale = clean_text(info.get('course_grade_scale'))
        grade_symbols = {grade.strip() for grade in grade_scale.split(',')}
        valid_from = syl.get('course_valid_from') or {}
        valid_to = syl.get('course_valid_to') or {}
        last_exam = info.get('course_last_exam')

        offerings = []
        for semester, rounds in (course_data.get('roundsBySemester') or {}).items():
            for round_data in rounds:
                period_text = clean_text(round_data.get('round_periods'))
                offerings.append({
                    'semester': semester_label(int(semester[:4]), int(semester[4:])),
                    'application_code': clean_text(round_data.get('round_application_code')),
                    'start_date': clean_text(round_data.get('round_start_date')),
                    'end_date': clean_text(round_data.get('round_end_date')),
                    'periods': sorted({int(p) for p in re.findall(r'\bP(\d+)\b', period_text)}),
                    'period_details': period_text,
                    'course_language': clean_text(round_data.get('round_tutoring_language')),
                    'campus': clean_text(round_data.get('round_course_place')),
                    'study_pace_percent': round_data.get('round_study_pace'),
                    'target_group': clean_text(round_data.get('round_target_group')),
                    'selection_criteria': clean_text(round_data.get('round_selection_criteria')),
                    'programmes': clean_text(round_data.get('round_part_of_programme')),
                    'is_cancelled': round_data.get('round_is_cancelled'),
                    'schedule_url': round_data.get('round_schedule') or '',
                })

        return {
            # Course-wide metadata for filtering and display
            'code': clean_text(info.get('course_code')),
            'name': clean_text(info.get('course_title')),
            'url': url,
            'credits': float(credits_match.group().replace(',', '.')) if credits_match else None,
            'course_level': clean_text(info.get('course_level_code_label')),
            'department': clean_text(info.get('course_department')),
            'main_subject': clean_text(info.get('course_main_subject')),
            'grade_scale': grade_scale,
            'is_pass_fail': grade_symbols == {'P', 'F'} if grade_scale else None,
            'is_discontinued': info.get('course_is_discontinued'),
            'is_being_discontinued': info.get('course_is_being_discontinued'),
            'discontinuation_details': clean_text(info.get('course_decision_to_discontinue')),
            'last_exam_semester': semester_label(*last_exam) if last_exam else '',
            'examiner': clean_text(info.get('course_examiners')),
            'has_syllabus': bool(syl),
            'syllabus_valid_from': semester_label(valid_from.get('year'), valid_from.get('semesterNumber')),
            'syllabus_valid_to': semester_label(valid_to.get('year'), valid_to.get('semesterNumber')),

            # Searchable course descriptions and syllabus content
            'description': clean_text(info.get('sellingText')),
            'course_content': clean_text(syl.get('course_content')),
            'learning_outcomes': clean_text(syl.get('course_goals')),
            'eligibility': clean_text(syl.get('course_eligibility')),
            'prerequisites': clean_text(info.get('course_prerequisites')),
            'recommended_prerequisites': clean_text(info.get('course_recommended_prerequisites')),
            'examination': clean_text(syl.get('course_examination')),
            'examination_comments': '\n'.join(filter(None, [
                clean_text(syl.get('course_examination_comments')),
                clean_text(syl.get('course_examination_comments_freetext')),
            ])),
            'final_grade_requirements': clean_text(syl.get('course_requirments_for_final_grade')),
            'literature': clean_text(syl.get('course_literature')),
            'course_structure': clean_text(info.get('course_disposition')),
            'ethical_approach': clean_text(syl.get('course_ethical')),
            'additional_regulations': clean_text(syl.get('course_additional_regulations')),
            'transitional_regulations': clean_text(syl.get('course_transitional_reg')),
            'supplemental_information': clean_text(info.get('course_supplemental_information')),
            'offerings': offerings,
        }

    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    encoded_page_info = soup.select_one("div.kth-content script")
    decoded_page_info = _extract_encoded_page_info(encoded_page_info)

    course_data = decoded_page_info['courseData']
    syl = _select_syllabus(course_data['syllabusList'])
    return _summarize_course(course_data, syl)



def main():
    school_dicts = scrape_courses_by_school()
    print(f'{len(school_dicts)} schools found')
    # scrape for course codes
    course_list = []
    course_codes = set() # only store unique courses
    for i, school in enumerate(school_dicts):
        school_course_dicts = scrape_school(school['url'])
        for course in school_course_dicts:
            if course['kod'] not in course_codes:
                course_codes.add(course['kod'])
                course_list.append(course)
    print(f'{len(course_codes)} num unique course codes')
    print(len(course_list))

    full_course_dicts = []
    total = len(course_list)
    errors = {}

    for i, course_dict in enumerate(course_list):
        try:
            full_course_dicts.append(
                scrape_course_page(course_dict['url'], timeout = 50)
            )
        except Exception as e:
            errors[course_dict['kod']] = str(e)
        if i % 5 == 0:
            print(f"{i}/{total} courses done", end="\r", flush=True)

    print()

    
    
if __name__ == '__main__':
    main()
