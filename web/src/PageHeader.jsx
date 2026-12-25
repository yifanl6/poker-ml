import React from "react"
import "./layout.css"

export function PageHeader({ title, details, children }) {
  return (
    <div className="pageHeader">
      <div className="pageBar">
        <h1>{title}</h1>
        {details && <div className="pageDetails">{details}</div>}
        {children && <div className="tools">{children}</div>}
      </div>
    </div>
  )
}
