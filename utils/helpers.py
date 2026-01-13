import pandas as pd
import numpy as np

def load_data(filepath):
    """Load CSV data"""
    return pd.read_csv(filepath)

def encode_time_slot(time_slot):
    """Encode time slot as numeric value"""
    slots = ['9:00-10:00', '10:00-11:00', '11:00-12:00', 
             '12:00-13:00', '14:00-15:00', '15:00-16:00', '16:00-17:00']
    return slots.index(time_slot) if time_slot in slots else -1

def encode_day(day):
    """Encode day as numeric value"""
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
    return days.index(day) if day in days else -1

def decode_day(day_num):
    """Decode numeric day back to name"""
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
    return days[day_num] if 0 <= day_num < len(days) else None

def decode_time_slot(slot_num):
    """Decode numeric time slot back to name"""
    slots = ['9:00-10:00', '10:00-11:00', '11:00-12:00', 
             '12:00-13:00', '14:00-15:00', '15:00-16:00', '16:00-17:00']
    return slots[slot_num] if 0 <= slot_num < len(slots) else None

def calculate_overlap(slot1, slot2):
    """Check if two time slots overlap"""
    return slot1 == slot2

def print_timetable(timetable_df):
    """Pretty print timetable"""
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
    slots = ['9:00-10:00', '10:00-11:00', '11:00-12:00', 
             '12:00-13:00', '14:00-15:00', '15:00-16:00', '16:00-17:00']
    
    print("\n" + "="*80)
    print("GENERATED TIMETABLE")
    print("="*80)
    
    for day in days:
        print(f"\n{day}:")
        print("-"*80)
        day_schedule = timetable_df[timetable_df['day'] == day]
        
        for slot in slots:
            slot_schedule = day_schedule[day_schedule['time_slot'] == slot]
            if not slot_schedule.empty:
                for _, row in slot_schedule.iterrows():
                    print(f"  {slot}: {row['subject_id']} - Teacher: {row['teacher_id']} - Room: {row['classroom_id']}")
            else:
                print(f"  {slot}: [FREE]")
    
    print("="*80 + "\n")